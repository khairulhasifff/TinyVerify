// Run: node src/lib/parse-log.test.ts  (Node 22+ strips the types)
import assert from "node:assert/strict";
import { parseLog } from "./parse-log.ts";

const ok = parseLog(`Preprocessing color/layout validation: PASSED
Bounding box: x=105, y=169, width=249, height=249
ONNX Input Name: input.1
ONNX Output Name: 683
Bounding box: x=108, y=171, width=243, height=243
Two-image cosine similarity: 0.982955
Verification threshold: 0.6
Verification result: SAME identity`);
assert.equal(ok.similarity, 0.982955);
assert.equal(ok.threshold, 0.6);
assert.equal(ok.same, true);
assert.deepEqual(ok.boxes[1], { x: 108, y: 171, width: 243, height: 243 });
assert.equal(ok.inputName, "input.1");
assert.equal(ok.validationPassed, true);

const diff = parseLog("Two-image cosine similarity: -0.12\nVerification result: DIFFERENT identity");
assert.equal(diff.similarity, -0.12);
assert.equal(diff.same, false);

const failed = parseLog("[SYSTEM-ERROR] Failed to generate embedding A.");
assert.equal(failed.similarity, null);
assert.equal(failed.same, null);
assert.equal(failed.boxes.length, 0);
assert.deepEqual(failed.failure, { image: "A", reason: "other" });
assert.equal(ok.failure, null);

const noFace = parseLog(`[SYSTEM-ERROR] No face detected in image: C:\\tmp\\b.jpg
[SYSTEM-ERROR] Failed to generate embedding B.`);
assert.deepEqual(noFace.failure, { image: "B", reason: "no-face" });

const unreadable = parseLog(`[SYSTEM-ERROR] Could not read image asset: x
[SYSTEM-ERROR] Failed to generate embedding A.`);
assert.deepEqual(unreadable.failure, { image: "A", reason: "unreadable" });
console.log("parse-log: all checks passed");
