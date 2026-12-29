import {test} from 'node:test';
import assert from 'node:assert/strict';
import {letterbox,coverage,nms,decodeCandidates,boxIoU} from '../src/inference.js';

test('letterbox preserves a rectangular image',()=>{
  assert.deepEqual(letterbox(1000,500,640),{scale:.64,resizedWidth:640,resizedHeight:320,left:0,top:160});
});
test('union counts overlapping masks only once',()=>{
  assert.equal(coverage([[1,1,0,0],[0,1,1,0]],2,2).percent,75);
  assert.equal(coverage([],2,2).percent,0);
});
test('NMS suppresses a low confidence duplicate',()=>{
  const a={box:[0,0,10,10],score:.4},b={box:[0,0,10,10],score:.9};
  assert.equal(boxIoU(a.box,b.box),1);
  assert.deepEqual(nms([a,b],.5,300),[b]);
});
test('decode one class, confidence and coefficients',()=>{
  const raw=new Float32Array([5,5,4,4,.8,.7]);
  const out=decodeCandidates(raw,[1,6,1],{confidence:.3,nms:.5,max_detections:300});
  assert.deepEqual(out[0].box,[3,3,7,7]);
  assert.equal(out.length,1);
  assert.deepEqual(decodeCandidates(raw,[1,6,1],{confidence:.9,nms:.5,max_detections:300}),[]);
});
