import './styles.css';
import {loadModel,analyze} from './inference.js';

const $=id=>document.getElementById(id);
const original=$('original'),result=$('result'),photo=$('photo');
let loaded=null,hasImage=false,analysis=null,analyzing=false,version=0;
const modelURL=new URL('models/',document.baseURI);

function updateButtons() {
  $('analyze').disabled=!loaded || !hasImage || analyzing;
  $('reset').disabled=!hasImage && !analyzing;
  for (const id of ['download','show-boxes','show-masks']) $(id).disabled=!analysis;
}

function clearAnalysis() {
  analysis=null;
  result.hidden=true;
  $('result-placeholder').hidden=false;
  for (const id of ['count','coverage','duration']) $(id).textContent='—';
  $('detections').replaceChildren();
  $('detection-heading').hidden=true;
}

async function chooseFile(file) {
  if (!file) return;
  const current=++version;
  clearAnalysis();
  hasImage=false;
  original.hidden=true;
  $('original-placeholder').hidden=false;
  $('filename').textContent='No image selected';
  updateButtons();
  if (!['image/jpeg','image/png'].includes(file.type) || file.size>15*1024*1024) {
    $('status').textContent='Choose a JPG or PNG image under 15 MB.';
    return;
  }
  try {
    const bitmap=await createImageBitmap(file,{imageOrientation:'from-image'});
    if (current!==version) {bitmap.close();return;}
    if (bitmap.width*bitmap.height>12_000_000) {
      bitmap.close();
      throw new Error('Image exceeds 12 megapixels. Choose a smaller photo.');
    }
    original.width=bitmap.width;original.height=bitmap.height;
    const context=original.getContext('2d');
    context.fillStyle='white';context.fillRect(0,0,original.width,original.height);
    context.drawImage(bitmap,0,0);bitmap.close();
    original.hidden=false;
    $('original-placeholder').hidden=true;
    hasImage=true;
    $('filename').textContent=`${file.name} · ${original.width} × ${original.height} px`;
    $('status').textContent=loaded?'Ready to analyze.':'Image ready. Waiting for the trained model.';
  } catch(error) {
    if (current===version) $('status').textContent=error.message || 'Could not decode this image.';
  }
  updateButtons();
  if (loaded && hasImage && !analyzing) void analyzeImage();
}

function render() {
  if (!analysis) return;
  result.width=original.width;result.height=original.height;
  const context=result.getContext('2d');
  context.drawImage(original,0,0);
  if ($('show-masks').checked) {
    const image=context.getImageData(0,0,result.width,result.height);
    for (let i=0;i<analysis.union.length;i++) {
      if (!analysis.union[i]) continue;
      image.data[i*4]=Math.round(image.data[i*4]*.55+240*.45);
      image.data[i*4+1]=Math.round(image.data[i*4+1]*.55+170*.45);
      image.data[i*4+2]=Math.round(image.data[i*4+2]*.55+40*.45);
    }
    context.putImageData(image,0,0);
  }
  if ($('show-boxes').checked) {
    context.strokeStyle='#ffcc52';
    context.lineWidth=Math.max(2,result.width/350);
    context.font=`600 ${Math.max(14,result.width/55)}px sans-serif`;
    for (const detection of analysis.detections) {
      const [x1,y1,x2,y2]=detection.box;
      context.strokeRect(x1,y1,x2-x1,y2-y1);
      context.fillStyle='#222';
      const label=`Pothole ${Math.round(detection.score*100)}%`;
      const fontSize=Math.max(14,result.width/55);
      const y=Math.max(fontSize,y1);
      context.fillRect(x1,y-fontSize,context.measureText(label).width+8,fontSize+4);
      context.fillStyle='#fff';
      context.fillText(label,x1+4,y);
    }
  }
  result.hidden=false;
  $('result-placeholder').hidden=true;
}

photo.addEventListener('change',()=>chooseFile(photo.files[0]));
const drop=$('drop-zone');
drop.addEventListener('dragover',event=>{event.preventDefault();drop.classList.add('dragging');});
drop.addEventListener('dragleave',()=>drop.classList.remove('dragging'));
drop.addEventListener('drop',event=>{event.preventDefault();drop.classList.remove('dragging');
  chooseFile(event.dataTransfer.files[0]);});
$('reset').addEventListener('click',()=>{
  version++;hasImage=false;photo.value='';clearAnalysis();original.hidden=true;
  original.width=original.height=result.width=result.height=1;
  $('original-placeholder').hidden=false;
  $('filename').textContent='No image selected';
  $('status').textContent='Choose an image to start.';updateButtons();
});
async function analyzeImage(){
  if (!loaded || !hasImage || analyzing) return;
  const current=version;analyzing=true;clearAnalysis();updateButtons();
  $('status').textContent='Analyzing image…';
  try {
    const computed=await analyze(original,loaded);
    if (current!==version) return;
    analysis=computed;
    $('count').textContent=analysis.detections.length;
    $('coverage').textContent=`${analysis.percent.toFixed(2)}%`;
    $('duration').textContent=`${Math.round(analysis.milliseconds)} ms`;
    for (const detection of analysis.detections) {
      const item=document.createElement('li');
      item.textContent=`Pothole · confidence ${(100*detection.score).toFixed(1)}%`;
      $('detections').append(item);
    }
    $('detection-heading').hidden=!analysis.detections.length;
    $('status').textContent=analysis.detections.length?'Analysis complete.':'No potholes detected at this threshold.';
    render();
  } catch(error) {
    if (current===version) $('status').textContent=`Analysis failed: ${error.message}`;
  } finally {
    analyzing=false;updateButtons();
    if (current!==version && hasImage && loaded) void analyzeImage();
  }
}
$('analyze').addEventListener('click',analyzeImage);
for (const id of ['show-boxes','show-masks']) $(id).addEventListener('change',render);
$('download').addEventListener('click',()=>{
  const link=document.createElement('a');link.download='roadcheck-result.png';link.href=result.toDataURL('image/png');link.click();
});
async function initializeModel() {
  try {
    loaded=await loadModel(modelURL);
    const ready=loaded.metadata.browser_parity_verified;
    $('model-state').textContent=ready?'Model 1 ready · runs on this device':'Model 1 loaded · browser verification pending';
    if (ready) $('model-state').classList.add('ready');
  } catch(error) {
    $('model-state').textContent=error.message || 'Trained model not installed yet.';
  }
  updateButtons();
  if (loaded && hasImage && !analyzing) void analyzeImage();
}
initializeModel();
