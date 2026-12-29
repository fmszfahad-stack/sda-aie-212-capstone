// Raw YOLO11 segmentation export. Verify the contract against the actual ONNX
// session before any prediction. Browser/Python parity requires the trained model.
export function letterbox(width, height, size) {
  const scale = Math.min(size / width, size / height);
  // OpenCV/Ultralytics use ties-to-even for the letterbox dimensions.
  const round = n => n % 1 === .5 ? Math.floor(n) + (Math.floor(n) % 2) : Math.round(n);
  const resizedWidth = Math.max(1,round(width * scale));
  const resizedHeight = Math.max(1,round(height * scale));
  return {scale, resizedWidth, resizedHeight,
    left: Math.max(0,Math.round((size-resizedWidth)/2-.1)),
    top: Math.max(0,Math.round((size-resizedHeight)/2-.1))};
}

export function boxIoU(a,b) {
  const overlap = Math.max(0,Math.min(a[2],b[2])-Math.max(a[0],b[0])) *
    Math.max(0,Math.min(a[3],b[3])-Math.max(a[1],b[1]));
  const union = (a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-overlap;
  return union > 0 ? overlap/union : 0;
}

export function nms(candidates, threshold, limit) {
  const sorted = candidates.slice().sort((a,b)=>b.score-a.score);
  const kept = [];
  for (const candidate of sorted) {
    if (kept.every(other=>boxIoU(candidate.box,other.box)<=threshold)) kept.push(candidate);
    if (kept.length===limit) break;
  }
  return kept;
}

export function coverage(masks, width, height) {
  const union = new Uint8Array(width*height);
  let total = 0;
  for (const mask of masks) {
    if (mask.length!==union.length) throw new Error('Mask size mismatch');
    for (let i=0;i<mask.length;i++) if (mask[i] && !union[i]) {union[i]=1;total++;}
  }
  return {union, percent:100*total/union.length};
}

function equalShape(a,b) { return a.length===b.length && a.every((v,i)=>v===b[i]); }

export async function loadModel(url) {
  const response = await fetch(new URL('metadata.json',url));
  if (!response.ok) throw new Error('Trained model not installed yet.');
  let metadata;
  try {metadata=await response.json();} catch {throw new Error('Trained model not installed yet.');}
  if (metadata.format!=='yolo11-seg-raw' || !metadata.python_postprocessing_parity_passed ||
      !equalShape(metadata.input_shape,[1,3,640,640]) || metadata.class_names?.join()!=='pothole')
    throw new Error('The trained-model contract is unavailable or has not passed Python parity.');
  const modelResponse=await fetch(new URL('model.onnx',url));
  if (!modelResponse.ok) throw new Error('Trained model not installed yet.');
  const bytes=await modelResponse.arrayBuffer();
  const hash=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)),
    x=>x.toString(16).padStart(2,'0')).join('');
  if (hash!==metadata.model_sha256) throw new Error('Model checksum does not match metadata.');
  const ort=await import('onnxruntime-web/wasm');
  ort.env.wasm.numThreads=1;
  const runtime=new URL('../runtime/',url);
  ort.env.wasm.wasmPaths={
    wasm:new URL('ort-wasm-simd-threaded.wasm',runtime).href,
    mjs:new URL('ort-wasm-simd-threaded.mjs',runtime).href
  };
  const session=await ort.InferenceSession.create(bytes,{executionProviders:['wasm']});
  if (session.inputNames.length!==1 || session.inputNames[0]!==metadata.input_name ||
      !session.outputNames.includes(metadata.predictions_name) ||
      !session.outputNames.includes(metadata.prototypes_name))
    throw new Error('Model input or output names differ from metadata.');
  return {ort,session,metadata};
}

function preprocess(canvas, metadata, ort) {
  const size=metadata.imgsz;
  const geometry=letterbox(canvas.width,canvas.height,size);
  const pixels=canvas.getContext('2d').getImageData(0,0,canvas.width,canvas.height).data;
  const plane=size*size, tensor=new Float32Array(plane*3);
  tensor.fill(metadata.letterbox_fill/255);
  const {resizedWidth,resizedHeight,left,top}=geometry;
  // Half-pixel bilinear sampling matches the model's Python letterbox resize.
  for (let y=0;y<resizedHeight;y++) {
    const sy=clip((y+.5)*canvas.height/resizedHeight-.5,canvas.height-1);
    const y0=Math.floor(sy), y1=Math.min(y0+1,canvas.height-1), fy=sy-y0;
    for (let x=0;x<resizedWidth;x++) {
      const sx=clip((x+.5)*canvas.width/resizedWidth-.5,canvas.width-1);
      const x0=Math.floor(sx), x1=Math.min(x0+1,canvas.width-1), fx=sx-x0;
      const i=(y+top)*size+x+left;
      const p00=(y0*canvas.width+x0)*4, p01=(y0*canvas.width+x1)*4;
      const p10=(y1*canvas.width+x0)*4, p11=(y1*canvas.width+x1)*4;
      for (let c=0;c<3;c++) {
        const a=pixels[p00+c]*(1-fx)+pixels[p01+c]*fx;
        const b=pixels[p10+c]*(1-fx)+pixels[p11+c]*fx;
        tensor[i+c*plane]=Math.round(a*(1-fy)+b*fy)/255;
      }
    }
  }
  return {tensor:new ort.Tensor('float32',tensor,[1,3,size,size]),geometry};
}

function clip(value,max) { return Math.min(max,Math.max(0,value)); }

export function decodeCandidates(values, shape, metadata) {
  const [,channels,count]=shape;
  const candidates=[];
  for (let i=0;i<count;i++) {
    const score=values[4*count+i];
    if (!(score>metadata.confidence)) continue;
    const x=values[i],y=values[count+i],w=values[2*count+i],h=values[3*count+i];
    if (![x,y,w,h].every(Number.isFinite) || w<=0 || h<=0) continue;
    const coefficients=Array.from({length:channels-5},(_,c)=>values[(c+5)*count+i]);
    candidates.push({score,box:[x-w/2,y-h/2,x+w/2,y+h/2],coefficients});
  }
  return nms(candidates,metadata.nms,metadata.max_detections);
}

function reconstruct(detection, prototype, geometry, width, height, metadata) {
  const [,channels,ph,pw]=prototype.dims;
  const logits=new Float32Array(ph*pw);
  for (let c=0;c<channels;c++) {
    const coefficient=detection.coefficients[c];
    for (let i=0;i<logits.length;i++) logits[i]+=coefficient*prototype.data[c*logits.length+i];
  }
  const box=detection.box.map((v,i)=>clip((v-(i%2?geometry.top:geometry.left))/geometry.scale,
    i%2?height:width));
  const gain=Math.min(pw/width,ph/height);
  const padX=(pw-width*gain)/2,padY=(ph-height*gain)/2;
  const left=Math.round(padX-.1),top=Math.round(padY-.1);
  const right=pw-Math.round(padX+.1),bottom=ph-Math.round(padY+.1);
  const mask=new Uint8Array(width*height);
  const threshold=Math.log(metadata.mask_threshold/(1-metadata.mask_threshold));
  for (let y=Math.ceil(box[1]);y<Math.ceil(box[3]);y++) {
    const sy=top+clip((y+.5)*(bottom-top)/height-.5,bottom-top-1);
    const y0=Math.floor(sy),y1=Math.min(y0+1,bottom-1),fy=sy-y0;
    for (let x=Math.ceil(box[0]);x<Math.ceil(box[2]);x++) {
      const sx=left+clip((x+.5)*(right-left)/width-.5,right-left-1);
      const x0=Math.floor(sx),x1=Math.min(x0+1,right-1),fx=sx-x0;
      const a=logits[y0*pw+x0]*(1-fx)+logits[y0*pw+x1]*fx;
      const b=logits[y1*pw+x0]*(1-fx)+logits[y1*pw+x1]*fx;
      if (a*(1-fy)+b*fy>threshold) mask[y*width+x]=1;
    }
  }
  return {box,score:detection.score,mask};
}

export async function analyze(canvas, loaded) {
  const {ort,session,metadata}=loaded;
  const start=performance.now();
  const width=canvas.width,height=canvas.height;
  const {tensor,geometry}=preprocess(canvas,metadata,ort);
  const outputs=await session.run({[metadata.input_name]:tensor});
  const prediction=outputs[metadata.predictions_name],prototype=outputs[metadata.prototypes_name];
  if (!equalShape(prediction.dims,metadata.predictions_shape) ||
      !equalShape(prototype.dims,metadata.prototypes_shape)) throw new Error('Unexpected output shape.');
  const detections=[],union=new Uint8Array(width*height);
  let total=0;
  for (const candidate of decodeCandidates(prediction.data,prediction.dims,metadata)) {
    const {box,score,mask}=reconstruct(candidate,prototype,geometry,width,height,metadata);
    let nonempty=false;
    for (let i=0;i<mask.length;i++) {
      if (!mask[i]) continue;
      nonempty=true;
      if (!union[i]) {union[i]=1;total++;}
    }
    if (nonempty) detections.push({box,score});
  }
  return {detections,union,percent:100*total/union.length,milliseconds:performance.now()-start};
}
