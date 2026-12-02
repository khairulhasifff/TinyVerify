import { LiveRun } from "@/components/live-run";
import Link from "next/link";
import { TensorExplorer } from "@/components/tensor-explorer";

const wrap = "mx-auto w-full max-w-6xl px-4 sm:px-6";

const specs = [
  ["Language", "C++17, CMake"],
  ["Detection", "OpenCV Haar cascade"],
  ["Model", "ArcFace, ONNX Runtime 1.26 (CPU)"],
  ["Input tensor", "[1, 3, 112, 112] float32"],
  ["Output", "512-float embedding"],
  ["Decision", "cosine ≥ 0.60 (uncalibrated)"],
];

const stages = [
  { fn: "cv::imread", file: "main.cpp", what: "Load the photo as 8-bit BGR.", out: "cv::Mat H×W×3 uint8" },
  { fn: "FaceDetector::detect", file: "face_detector.cpp", what: "Grayscale, detectMultiScale, keep the largest box.", out: "cv::Rect" },
  { fn: "FaceDetector::crop_face", file: "face_detector.cpp", what: "Copy the face region out of the frame.", out: "cv::Mat crop" },
  { fn: "ImagePreprocessor::preprocess", file: "image_preprocessor.cpp", what: "Resize to 112×112, BGR→RGB, scale to [−1, 1], reorder HWC→CHW.", out: "vector<float>(37,632)" },
  { fn: "FaceVerifier::generate_embedding", file: "face_verifier.cpp", what: "Check input size, bind tensor, session.Run, check output size.", out: "vector<float>(512)" },
  { fn: "FaceVerifier::compute_similarity", file: "face_verifier.cpp", what: "dot(a, b) / (‖a‖·‖b‖). Throws on empty, mismatched or zero-norm input.", out: "float in [−1, 1]" },
  { fn: "FaceVerifier::verify_pair", file: "face_verifier.cpp", what: "Compare the score to the threshold (default 0.60).", out: "VerificationResult" },
];

const inputCheck = `constexpr size_t EXPECTED_TENSOR_SIZE = 1 * 3 * 112 * 112;
if (input_tensor_data.size() != EXPECTED_TENSOR_SIZE)
    throw std::runtime_error("Invalid ArcFace input tensor size. ...");`;

const outputCheck = `constexpr size_t EXPECTED_ARCFACE_EMBEDDING_SIZE = 512;
if (output_element_count != EXPECTED_ARCFACE_EMBEDDING_SIZE)
    throw std::runtime_error("Invalid ArcFace output embedding size. ...");`;

const preprocessCode = `cv::resize(image, resized, cv::Size(112, 112));
cv::cvtColor(resized, rgb, cv::COLOR_BGR2RGB);
rgb.convertTo(f, CV_32FC3, 1.0 / 127.5, -1.0);   // (x - 127.5) / 127.5
for c, y, x:
    tensor[c*112*112 + y*112 + x] = f.at<cv::Vec3f>(y, x)[c];`;

const done = [
  "OpenCV loading, Haar detection, cropping",
  "Preprocessing with a built-in BGR→RGB / CHW self-test",
  "ONNX Runtime session and ArcFace inference",
  "Input (37,632) and output (512) size checks",
  "Cosine similarity and verify_pair()",
  "CLI: TinyVerify image_a image_b [output_dir]",
];
const gaps = [
  "Threshold 0.60 is not calibrated on a dataset",
  "No liveness check: a photo of a photo passes",
  "No face alignment: crop is the raw Haar box",
  "pybind11 bindings and benchmarks not started",
];

function Code({ children }: { children: string }) {
  return (
    <pre className="overflow-x-auto rounded-md bg-ink p-4 font-mono text-[12.5px] leading-relaxed text-[#d6dde6]">
      <code>{children}</code>
    </pre>
  );
}

function Section({ id, title, lead, children }: { id: string; title: string; lead: string; children: React.ReactNode }) {
  return (
    <section id={id} className="scroll-mt-6 border-t border-rule py-16">
      <div className={wrap}>
        <h2 className="text-2xl font-semibold sm:text-3xl">{title}</h2>
        <p className="mt-3 max-w-2xl leading-relaxed text-slate">{lead}</p>
        <div className="mt-8">{children}</div>
      </div>
    </section>
  );
}

export default function Home() {
  return (
    <>
      <header className={`${wrap} flex flex-wrap items-center justify-between gap-x-8 gap-y-2 py-5`}>
        <a href="#" className="font-mono text-sm font-semibold">tinyverify</a>
        <nav aria-label="Sections">
          <ul className="flex flex-wrap items-center gap-x-5 gap-y-1 text-sm text-slate">
            <li><Link href="/try" className="font-medium text-id-blue hover:underline hover:underline-offset-4">Try it</Link></li>
            {[["run", "Reference run"], ["pipeline", "Pipeline"], ["tensor", "Tensor"], ["contract", "Model contract"], ["build", "Build"]].map(([id, label]) => (
              <li key={id}><a href={`#${id}`} className="hover:text-ink hover:underline hover:underline-offset-4">{label}</a></li>
            ))}
          </ul>
        </nav>
      </header>

      <main>
        <section className={`${wrap} grid gap-10 pt-10 pb-16 lg:grid-cols-[1.2fr_1fr] lg:items-end`}>
          <div>
            <h1 className="text-5xl font-semibold sm:text-7xl">TinyVerify</h1>
            <p className="mt-5 max-w-xl text-lg leading-relaxed text-slate">
              Face verification in C++. OpenCV finds and prepares each face, ArcFace on ONNX Runtime turns it
              into 512 numbers, and cosine similarity decides if two photos show the same person.
            </p>
            <Link href="/try" className="mt-8 inline-flex h-12 items-center rounded-md bg-id-blue px-6 font-medium text-white">
              Try it with your photos
            </Link>
          </div>
          <dl className="grid grid-cols-1 border-t border-rule sm:grid-cols-2 lg:grid-cols-1">
            {specs.map(([k, v]) => (
              <div key={k} className="flex justify-between gap-4 border-b border-rule py-2.5 text-sm">
                <dt className="text-slate">{k}</dt>
                <dd className="text-right font-mono">{v}</dd>
              </div>
            ))}
          </dl>
        </section>

        <Section id="run" title="Reference run" lead="The bundled demo pair, with nothing uploaded. Shows the parsed result, the debug images and the full console output of TinyVerify.exe.">
          <LiveRun />
        </Section>

        <Section id="pipeline" title="Pipeline" lead="Each image goes through the same seven calls. Two embeddings meet only at the last two steps.">
          <ol className="divide-y divide-rule border-y border-rule">
            {stages.map((s, i) => (
              <li key={s.fn} className="grid gap-1 py-4 sm:grid-cols-[2.5rem_minmax(0,18rem)_minmax(0,1fr)_minmax(0,12rem)] sm:items-baseline sm:gap-4">
                <span className="font-mono text-sm text-slate">{i + 1}</span>
                <span>
                  <code className="font-mono text-[13px] font-semibold break-words">{s.fn}</code>
                  <span className="block text-xs text-slate">src/{s.file}</span>
                </span>
                <span className="leading-relaxed">{s.what}</span>
                <code className="font-mono text-[13px] text-id-blue">{s.out}</code>
              </li>
            ))}
          </ol>
        </Section>

        <Section id="tensor" title="Inside the input tensor" lead="ArcFace wants channel-first floats. Point at any pixel to see its bytes, the normalized floats and where each one lands in the flat 37,632-float buffer.">
          <TensorExplorer />
          <div className="mt-8 max-w-3xl">
            <Code>{preprocessCode}</Code>
            <p className="mt-3 text-sm text-slate">
              The binary self-tests this on start: a pure BGR red pixel must come out as R=1, G=−1, B=−1 in
              channel order.
            </p>
          </div>
        </Section>

        <Section id="contract" title="Model contract" lead="FaceVerifier owns everything ONNX. It refuses to run on a wrong-sized input and refuses to accept a wrong-sized output as an embedding.">
          <div className="grid gap-6 lg:grid-cols-2 [&>*]:min-w-0">
            <div>
              <h3 className="mb-2 font-medium">Before session.Run</h3>
              <Code>{inputCheck}</Code>
            </div>
            <div>
              <h3 className="mb-2 font-medium">After session.Run</h3>
              <Code>{outputCheck}</Code>
            </div>
          </div>
          <div className="mt-6 rounded-md border border-rule bg-panel p-5">
            <p className="font-mono text-sm">similarity = Σ aᵢbᵢ / (√Σ aᵢ² · √Σ bᵢ²) &nbsp;&nbsp;→&nbsp;&nbsp; is_same_identity = similarity ≥ threshold</p>
          </div>
        </Section>

        <Section id="status" title="Status" lead="What works today and what is still open.">
          <div className="grid gap-8 sm:grid-cols-2">
            <div>
              <h3 className="font-medium text-pass">Working</h3>
              <ul className="mt-3 list-disc space-y-1.5 pl-5 leading-relaxed">{done.map((d) => <li key={d}>{d}</li>)}</ul>
            </div>
            <div>
              <h3 className="font-medium text-fail">Open</h3>
              <ul className="mt-3 list-disc space-y-1.5 pl-5 leading-relaxed">{gaps.map((g) => <li key={g}>{g}</li>)}</ul>
            </div>
          </div>
        </Section>

        <Section id="build" title="Build and run" lead="Windows, Visual Studio 2022 or later. OpenCV and ONNX Runtime go in third_party/, the model in models/arcface_buffalo_1.onnx. CMake copies data/, models/ and the DLLs next to the binary.">
          <div className="grid gap-6 lg:grid-cols-2 [&>*]:min-w-0">
            <div>
              <h3 className="mb-2 font-medium">C++ (Developer Command Prompt)</h3>
              <Code>{`cmake -S . -B out/build/x64-Debug -G Ninja -DCMAKE_BUILD_TYPE=Debug
cmake --build out/build/x64-Debug
cd out/build/x64-Debug
TinyVerify.exe                         # bundled demo pair
TinyVerify.exe id.jpg selfie.jpg out   # your own pair`}</Code>
            </div>
            <div>
              <h3 className="mb-2 font-medium">This site</h3>
              <Code>{`cd site
npm install
npm run dev
# other build folder:
# TINYVERIFY_BUILD_DIR=C:\\path\\to\\build npm run dev`}</Code>
            </div>
          </div>
        </Section>
      </main>

      <footer className="border-t border-rule">
        <p className={`${wrap} py-6 text-sm text-slate`}>TinyVerify. A learning project in deployment-side face verification.</p>
      </footer>
    </>
  );
}
