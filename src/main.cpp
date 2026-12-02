#include <iostream>
#include <vector>
#include <string>
#include <cmath>
#include <filesystem>

#include <opencv2/opencv.hpp>
#include <opencv2/core/utils/logger.hpp>

#include "image_preprocessor.h"
#include "face_detector.h"
#include "face_verifier.h"

/**
 * ============================================================================
 * TINYVERIFY — PIPELINE ORCHESTRATION ENTRYPOINT
 * ============================================================================
 *
 * Project Role:
 *
 * This file is the top-level orchestration layer for TinyVerify.
 *
 * It connects:
 *
 * - OpenCV image loading
 * - OpenCV / Haar Cascade face detection
 * - face cropping
 * - ImagePreprocessor tensor buffer preparation
 * - FaceVerifier embedding generation
 * - ArcFace ONNX inference through FaceVerifier
 * - verification result reporting
 *
 * Current Engineering Goal:
 *
 * Move from a one-image self-similarity sanity test into a two-image
 * embedding comparison test.
 *
 * Previous behavior:
 *
 * image A
 *     ↓
 * embedding A
 *     ↓
 * compare embedding A against itself
 *
 * New behavior:
 *
 * image A
 *     ↓
 * embedding A
 *
 * image B
 *     ↓
 * embedding B
 *
 * embedding A + embedding B
 *     ↓
 * FaceVerifier::verify_pair(...)
 *     ↓
 * VerificationResult
 *
 * Frameworks Used:
 *
 * - OpenCV:
 *   Used for image loading, face detection, drawing debug rectangles,
 *   image cropping, and saving debug output images.
 *
 * - ONNX Runtime:
 *   Used indirectly through FaceVerifier to create input tensors and execute
 *   the ArcFace ONNX model.
 *
 * - ArcFace:
 *   Deep face-recognition model that converts a face image into a
 *   512-dimensional embedding vector.
 *
 * - TinyVerify custom modules:
 *   FaceDetector       → detects and crops faces
 *   ImagePreprocessor  → converts cropped face image into CHW float tensor
 *   FaceVerifier       → runs ONNX inference, compares embeddings, and returns a verification result
 *
 * ============================================================================
 */


 /**
  * ============================================================================
  * FUNCTION: process_image_to_embedding
  * ============================================================================
  *
  * Responsibility:
  *
  * Run the full single-image pipeline and return one ArcFace embedding.
  *
  * This helper function exists because the same full pipeline must be run for
  * both person_a.jpg and person_b.jpg.
  *
  * Without this helper, main() would need to duplicate the same image loading,
 * face detection, cropping, preprocessing, and embedding generation code
 * twice.
  *
  * Full Internal Flow:
  *
  * Image Path
  *     ↓
  * cv::imread
  *     ↓
  * cv::Mat image
  *     ↓
  * FaceDetector::detect
  *     ↓
  * Face bounding box
  *     ↓
  * Debug rectangle image export
  *     ↓
  * FaceDetector::crop_face
  *     ↓
  * Cropped face image
  *     ↓
  * ImagePreprocessor::preprocess
  *     ↓
 * CHW float tensor buffer
 *     ↓
 * FaceVerifier::generate_embedding
 *     ↓
 * ONNX Runtime tensor binding inside FaceVerifier
 *     ↓
 * 512-dimensional ArcFace embedding
  *
  * Parameters:
  *
  * image_path:
  *     Path to the input image on disk.
  *
  * output_dir:
  *     Folder where debug images are written (default: output/).
  *     An empty path skips debug images.
  *
  * debug_prefix:
  *     Prefix used when saving debug images to output_dir.
  *     Example:
  *     - person_a_detected_face.jpg
  *     - person_a_cropped_face.jpg
  *
  * detector:
  *     Existing FaceDetector instance.
  *
  * preprocessor:
  *     Existing ImagePreprocessor instance.
  *
  * verifier:
  *     Existing FaceVerifier instance holding the ArcFace ONNX Runtime session.
  *
  *
  * Return:
  *
  * std::vector<float>
  *     A real ArcFace embedding vector.
  *
  * Failure Behavior:
  *
  * Returns an empty vector if:
  * - the image cannot be loaded
  * - no face is detected
  *
  * ============================================================================
  */
std::vector<float> process_image_to_embedding(
    const std::string& image_path,
    const std::filesystem::path& output_dir,
    const std::string& debug_prefix,
    const std::string& display_label,
    FaceDetector& detector,
    ImagePreprocessor& preprocessor,
    FaceVerifier& verifier
) {
    /**
     * ========================================================================
     * STAGE A1 — IMAGE INGESTION
     * ========================================================================
     *
     * Framework:
     * OpenCV
     *
     * cv::imread loads an image file from disk and decodes it into a cv::Mat.
     *
     * Important:
     * OpenCV loads images in BGR channel order by default.
     * TinyVerify's ImagePreprocessor is responsible for converting BGR to RGB.
     * ========================================================================
     */
    cv::Mat input_image = cv::imread(image_path);
    std::cout << std::endl;
    std::cout << "[" << display_label << "]" << std::endl;
    std::cout << "Input image: " << image_path << std::endl;

    /**
     * ========================================================================
     * STAGE A2 — IMAGE LOAD VALIDATION
     * ========================================================================
     *
     * Defensive check to prevent the rest of the pipeline from running on an
     * invalid or missing image.
     * ========================================================================
     */
    if (input_image.empty()) {
        std::cerr << "[SYSTEM-ERROR] Could not read image asset: "
            << image_path
            << std::endl;

        return {};
    }

    /**
     * ========================================================================
     * STAGE A3 — FACE DETECTION
     * ========================================================================
     *
     * Framework:
     * OpenCV Haar Cascade through TinyVerify FaceDetector.
     *
     * The detector scans the image and returns a cv::Rect describing the
     * detected face location.
     *
     * Output:
     * - x coordinate
     * - y coordinate
     * - width
     * - height
     * ========================================================================
     */
    cv::Rect face_box = detector.detect(input_image);

    /**
     * ========================================================================
     * STAGE A4 — FACE DETECTION VALIDATION
     * ========================================================================
     *
     * If no face is found, this image cannot produce a valid ArcFace embedding.
     * ========================================================================
     */
    if (face_box.empty()) {
        std::cerr << "[SYSTEM-ERROR] No face detected in image: "
            << image_path
            << std::endl;

        return {};
    }

    /**
     * ========================================================================
     * STAGE A5 — DEBUG VISUALIZATION
     * ========================================================================
     *
     * Framework:
     * OpenCV
     *
     * clone() is used so the debug rectangle does not modify the original image
     * that will later be used for cropping.
     *
     * This keeps the inference input clean.
     * ========================================================================
     */
    std::string detected_output =
        (output_dir / (debug_prefix + "_detected_face.jpg")).generic_string();

    const bool save_debug = !output_dir.empty();
    if (save_debug) {
        cv::Mat debug_image = input_image.clone();

        cv::rectangle(
            debug_image,
            face_box,
            cv::Scalar(0, 255, 0),
            2
        );

        cv::imwrite(detected_output, debug_image);
    }

    /**
     * ========================================================================
     * STAGE A6 — FACE REGION EXTRACTION
     * ========================================================================
     *
     * Framework:
     * OpenCV through TinyVerify FaceDetector.
     *
     * The model should receive the face region, not the full background image.
     * ========================================================================
     */
    cv::Mat cropped_face =
        detector.crop_face(input_image, face_box);

    std::string cropped_output =
        (output_dir / (debug_prefix + "_cropped_face.jpg")).generic_string();

    if (save_debug) {
        cv::imwrite(cropped_output, cropped_face);
    }

    /**
     * ========================================================================
     * STAGE A7 — FACE DETECTION DEBUG LOGGING
     * ========================================================================
     *
     * These logs make it clear which image was processed and what face region
     * was detected.
     * ========================================================================
     */
    std::cout << "Face detected successfully" << std::endl;

    std::cout << "Bounding box: "
        << "x=" << face_box.x
        << ", y=" << face_box.y
        << ", width=" << face_box.width
        << ", height=" << face_box.height
        << std::endl;

    if (save_debug) {
        std::cout << "Saved debug image: "
            << detected_output
            << std::endl;

        std::cout << "Saved cropped face: "
            << cropped_output
            << std::endl;
    }

    /**
     * ========================================================================
     * STAGE A8 — IMAGE PREPROCESSING
     * ========================================================================
     *
     * Framework:
     * OpenCV inside TinyVerify ImagePreprocessor.
     *
     * Expected preprocessing responsibilities:
     *
     * Cropped Face
     *     ↓
     * Resize to 112x112
     *     ↓
     * BGR to RGB conversion
     *     ↓
     * Float normalization
     *     ↓
     * HWC to CHW layout conversion
     *
     * Output:
     * Flat std::vector<float> containing:
     *
     * 1 * 3 * 112 * 112 = 37,632 float values
     *
     * This is the tensor buffer that ONNX Runtime will bind.
     * ========================================================================
     */
    std::vector<float> model_input =
        preprocessor.preprocess(cropped_face);

    /**
     * ========================================================================
     * STAGE A9 — PREPROCESSED TENSOR BUFFER SUMMARY
     * ========================================================================
     *
     * Framework:
     * TinyVerify orchestration logging
     * 
     * Purpose:
     * Print the model input contract expected by FaceVerifier.
     *
     * ArcFace Buffalo expects input shape:
     *
     * [batch, channels, height, width]
     *
     * [1, 3, 112, 112]
     *
     * Meaning:
     * - 1 image
     * - 3 RGB channels
     * - 112 pixel height
     * - 112 pixel width
     * ========================================================================
     */
    std::cout << "Preprocessed tensor shape: [1, 3, 112, 112]" << std::endl;
    std::cout << "Tensor size: " << model_input.size() << std::endl;

    /**
     * ========================================================================
     * STAGE A10 — ARCFACE EMBEDDING GENERATION
     * ========================================================================
     *
     * Architecture:
     *
     * main.cpp remains the orchestration layer.
     *
     * It does not create ONNX Runtime tensors directly.
     * Instead, it passes the preprocessed CHW float buffer to FaceVerifier.
     *
     * FaceVerifier owns:
     * - ONNX Runtime memory descriptor creation
     * - Ort::Value tensor creation
     * - ONNX input/output binding
     * - session_.Run(...)
     * - embedding extraction
     *
     * Current Flow:
     *
     * CHW float tensor buffer
     *     ↓
     * FaceVerifier::generate_embedding(...)
     *     ↓
     * ONNX Runtime tensor binding
     *     ↓
     * ArcFace inference
     *     ↓
     * 512-dimensional embedding
     * ========================================================================
     */
    std::vector<float> embedding =
        verifier.generate_embedding(model_input);

    /**
     * ========================================================================
     * STAGE A11 — EMBEDDING OUTPUT LOGGING
     * ========================================================================
     *
     * Framework:
     * ONNX Runtime + ArcFace ONNX model
     *
     * FaceVerifier::generate_embedding() is responsible for:
     *
     * - passing the tensor into session_.Run(...)
     * - reading the output tensor
     * - converting the output to std::vector<float>
     *
     * Expected output:
     * 512-dimensional ArcFace embedding.
     * ========================================================================
     */
    std::cout << "ArcFace embedding size: "
        << embedding.size()
        << std::endl;

    std::cout << "-----------------------------------" << std::endl;

    return embedding;
}

/**
 * ============================================================================
 * FUNCTION: validate_preprocessing_color_layout
 * ============================================================================
 *
 * Responsibility:
 *
 * Run a controlled preprocessing sanity check for BGR → RGB conversion and
 * CHW tensor layout.
 *
 * Why This Exists:
 *
 * OpenCV stores color images in BGR order by default.
 * ArcFace-style model inputs usually expect RGB channel order.
 *
 * TinyVerify's ImagePreprocessor is responsible for:
 *
 * BGR image
 *     ↓
 * RGB conversion
 *     ↓
 * normalization
 *     ↓
 * CHW tensor layout
 *
 * This test creates a known solid red OpenCV image:
 *
 * cv::Scalar(0, 0, 255)
 *
 * In OpenCV BGR order, that means:
 *
 * B = 0
 * G = 0
 * R = 255
 *
 * After preprocessing, the first pixel in CHW layout should be:
 *
 * R = 1.0
 * G = -1.0
 * B = -1.0
 *
 * This validates both:
 * - BGR → RGB channel conversion
 * - HWC → CHW tensor indexing
 *
 * Current Limitation:
 *
 * This is a simple sanity check, not a full unit test framework.
 *
 * ============================================================================
 */
bool validate_preprocessing_color_layout(ImagePreprocessor& preprocessor)
{
    constexpr int image_width = 112;
    constexpr int image_height = 112;
    constexpr int channel_size = image_width * image_height;

    cv::Mat red_bgr_image(
        image_height,
        image_width,
        CV_8UC3,
        cv::Scalar(0, 0, 255)
    );

    std::vector<float> tensor =
        preprocessor.preprocess(red_bgr_image, true);

    if (tensor.size() != channel_size * 3) {
        std::cerr << "[PREPROCESS-VALIDATION-ERROR] Unexpected tensor size: "
            << tensor.size()
            << std::endl;

        return false;
    }

    const float r = tensor[0];
    const float g = tensor[channel_size];
    const float b = tensor[channel_size * 2];

    std::cout << std::endl;
    std::cout << "[Preprocessing Validation]" << std::endl;
    std::cout << "Controlled input: OpenCV BGR red pixel cv::Scalar(0, 0, 255)" << std::endl;
    std::cout << "Expected RGB CHW first pixel: R=1, G=-1, B=-1" << std::endl;
    std::cout << "Observed RGB CHW first pixel: "
        << "R=" << r
        << ", G=" << g
        << ", B=" << b
        << std::endl;

    const bool is_valid =
        // 255 * (1/127.5) - 1 lands a float ULP below 1.0, so compare with a tolerance
        (std::abs(r - 1.0f) < 1e-5f) &&
        (std::abs(g + 1.0f) < 1e-5f) &&
        (std::abs(b + 1.0f) < 1e-5f);

    std::cout << "Preprocessing color/layout validation: "
        << (is_valid ? "PASSED" : "FAILED")
        << std::endl;
    std::cout << "-----------------------------------" << std::endl;

    return is_valid;
}


/**
 * Runs one A/B comparison with already-loaded components and prints the
 * [Comparison] block. Returns false when either image yields no embedding.
 * Shared by the one-shot CLI and --serve mode.
 */
bool compare_pair(
    const std::string& image_a_path,
    const std::string& image_b_path,
    const std::filesystem::path& output_dir,
    FaceDetector& detector,
    ImagePreprocessor& preprocessor,
    FaceVerifier& verifier
) {
    constexpr const char* image_a_debug_prefix = "person_a";
    constexpr const char* image_b_debug_prefix = "person_b";
    constexpr const char* image_a_label = "Image A";
    constexpr const char* image_b_label = "Image B";

    // cv::imwrite does not create folders. An empty output_dir skips debug images.
    if (!output_dir.empty()) {
        std::filesystem::create_directories(output_dir);
    }

    /**
     * ========================================================================
     * STAGE 6 — GENERATE EMBEDDING A
     * ========================================================================
     *
     * Input:
     * image_a_path, as passed in (data/person_a.jpg is only main()'s default)
     *
     * Output:
     * embedding_a
     *
     * This should be a real 512-dimensional ArcFace embedding.
     * ========================================================================
     */
    std::vector<float> embedding_a =
        process_image_to_embedding(
            image_a_path,
            output_dir,
            image_a_debug_prefix,
            image_a_label,
            detector,
            preprocessor,
            verifier
        );

    if (embedding_a.empty()) {
        std::cerr << "[SYSTEM-ERROR] Failed to generate embedding A." << std::endl;
        return false;
    }

    /**
     * ========================================================================
     * STAGE 7 — GENERATE EMBEDDING B
     * ========================================================================
     *
     * Input:
     * image_b_path, as passed in (data/person_b.jpg is only main()'s default)
     *
     * Output:
     * embedding_b
     *
     * This should also be a real 512-dimensional ArcFace embedding.
     * ========================================================================
     */
    std::vector<float> embedding_b =
        process_image_to_embedding(
            image_b_path,
            output_dir,
            image_b_debug_prefix,
            image_b_label,
            detector,
            preprocessor,
            verifier
        );

    if (embedding_b.empty()) {
        std::cerr << "[SYSTEM-ERROR] Failed to generate embedding B." << std::endl;
        return false;
    }

    /**
     * ========================================================================
     * STAGE 8 — TWO-IMAGE VERIFICATION DECISION
     * ========================================================================
     *
     * Framework:
     * TinyVerify FaceVerifier verification layer
     *
     * This delegates two-image verification to FaceVerifier:
     *
     * embedding_a
     *     ↓
     * embedding_b
     *     ↓
     * FaceVerifier::verify_pair(...)
     *     ↓
     * VerificationResult
     *
     * Expected behavior:
     *
     * - Same or very similar face images should produce a higher score.
     * - Different identities should usually produce a lower score.
     *
     * Important:
     * 
     * This stage now applies a temporary, uncalibrated threshold to convert
     * the cosine similarity score into a basic SAME / DIFFERENT identity result.
     *
     * This is still not a production-grade verification decision because the
     * threshold has not been calibrated with a real evaluation dataset.
     * ========================================================================
     */
    std::cout << std::endl;
    std::cout << "[Comparison]" << std::endl;

    /**
     * FaceVerifier now owns the verification decision workflow.
     *
     * main.cpp no longer directly applies:
     *
     * similarity >= verification_threshold
     *
     * Instead, main.cpp asks FaceVerifier to verify the pair and then prints the
     * structured VerificationResult.
     */
    VerificationResult result =
        verifier.verify_pair(embedding_a, embedding_b);

    std::cout << "Two-image cosine similarity: "
        << result.similarity
        << std::endl;

    std::cout << "Verification threshold: "
        << result.threshold
        << std::endl;

    std::cout << "Verification result: "
        << (result.is_same_identity ? "SAME identity" : "DIFFERENT identity")
        << std::endl;

    return true;
}

/**
 * ============================================================================
 * FUNCTION: main
 * ============================================================================
 *
 * Responsibility:
 *
 * Read the command line, load the detector, preprocessor and verifier once,
 * then hand each image pair to compare_pair().
 *
 * Ways To Run:
 *
 * TinyVerify
 *     Compares the bundled pair data/person_a.jpg and data/person_b.jpg.
 *
 * TinyVerify image_a image_b [output_dir]
 *     Compares the two given images. Debug images go to output_dir
 *     (default: output/, also used for the bundled pair).
 *
 * TinyVerify --serve
 *     Keeps the model loaded and compares one pair per stdin line. A request
 *     without an output_dir saves no debug images.
 *
 * Anything else prints the usage line and returns 2.
 *
 * Flow For Each Pair:
 *
 * image A
 *     ↓
 * embedding A
 *
 * image B
 *     ↓
 * embedding B
 *
 * embedding A + embedding B
 *     ↓
 * FaceVerifier::verify_pair(...)
 *     ↓
 * VerificationResult
 *
 * Important:
 *
 * Threshold-based same/different identity decisions are currently handled
 * through FaceVerifier::verify_pair() using a temporary threshold.
 *
 * ============================================================================
 */
// Function-try-block: ONNX Runtime, OpenCV and FaceVerifier report failures
// (missing model, bad tensor size, missing cascade) by throwing. Catch them
// here so the user sees the reason instead of an unexplained abort.
int main(int argc, char* argv[]) try {

    // Usage: TinyVerify [image_a image_b [output_dir]] | --serve. No arguments runs the bundled demo pair.
    const bool serve = argc == 2 && std::string(argv[1]) == "--serve";
    if (!serve && argc != 1 && argc != 3 && argc != 4) {
        std::cerr << "Usage: TinyVerify [image_a image_b [output_dir]] | --serve" << std::endl;
        return 2;
    }

    const std::string image_a_path = argc >= 3 ? argv[1] : "data/person_a.jpg";
    const std::string image_b_path = argc >= 3 ? argv[2] : "data/person_b.jpg";
    const std::filesystem::path output_dir = argc == 4 ? argv[3] : "output";

    /**
     * ========================================================================
     * STAGE 1 — OPENCV LOG CONFIGURATION
     * ========================================================================
     *
     * Framework:
     * OpenCV
     *
     * This suppresses noisy OpenCV INFO logs so TinyVerify's own pipeline logs
     * are easier to read.
     * ========================================================================
     */
    cv::utils::logging::setLogLevel(
        cv::utils::logging::LOG_LEVEL_ERROR
    );

    std::cout << "TinyVerify initialized successfully" << std::endl;
    std::cout << "-----------------------------------" << std::endl;

    /**
     * ========================================================================
     * STAGE 1B — DEMO INPUT CONFIGURATION
     * ========================================================================
     *
     * Purpose:
     *
     * Define the current two-image verification demo inputs in one place.
     *
     * Architectural Reason:
     *
     * main.cpp is the orchestration layer.
     *
     * It should be responsible for choosing:
     * - which detector asset is used
     * - which ArcFace ONNX model is used
     * - which input images are used
     * - what labels appear in runtime logs
     * - what filename prefixes are used for debug artifacts
     *
     * However, those values should not be scattered directly inside function
     * calls throughout the pipeline.
     *
     * Keeping them as named constants makes the demo easier to read and easier
     * to change later.
     *
     * Current Demo Flow:
     *
     * image_a_path
     *     ↓
     * process_image_to_embedding(...)
     *     ↓
     * embedding_a
     *
     * image_b_path
     *     ↓
     * process_image_to_embedding(...)
     *     ↓
     * embedding_b
     *
     * embedding_a + embedding_b
     *     ↓
     * FaceVerifier::verify_pair(...)
     *     ↓
     * VerificationResult
     *
     * Future Direction:
     *
     * The remaining constants can later be replaced by:
     * - config files
     * - batch evaluation inputs
     *
     * Current State:
     *
     * The two image paths and the debug output folder come from the command
     * line (see the top of main). Asset paths stay hardcoded.
     * ========================================================================
     */

    constexpr const char* cascade_path =
        "data/haarcascade_frontalface_default.xml";

    constexpr const char* arcface_model_path =
        "models/arcface_buffalo_1.onnx";

    /**
     * ========================================================================
     * STAGE 2 — FACE DETECTOR INITIALIZATION
     * ========================================================================
     *
     * Framework:
     * OpenCV Haar Cascade
     *
     * The Haar Cascade XML file contains pre-trained classical vision patterns
     * used to locate frontal faces.
     * ========================================================================
     */
    FaceDetector detector(
        cascade_path
    );

    /**
     * ========================================================================
     * STAGE 3 — IMAGE PREPROCESSOR INITIALIZATION
     * ========================================================================
     *
     * Framework:
     * OpenCV + TinyVerify preprocessing layer
     *
     * This object prepares cropped face images for ArcFace.
     * ========================================================================
     */
    ImagePreprocessor preprocessor;

    /**
     * ========================================================================
     * STAGE 3B — OPTIONAL PREPROCESSING VALIDATION
     * ========================================================================
     *
     * Purpose:
     *
     * Run a controlled sanity check for preprocessing correctness before the
     * real face verification pipeline starts.
     *
     * Architectural Reason:
     *
     * ImagePreprocessor is responsible for enforcing the model input contract:
     *
     * OpenCV BGR image
     *     ↓
     * Resize to 112x112
     *     ↓
     * BGR → RGB conversion
     *     ↓
     * Normalize to float [-1.0, 1.0]
     *     ↓
     * HWC → CHW tensor layout
     *
     * This validation confirms that the preprocessing layer produces the
     * expected RGB CHW tensor values for a controlled input image.
     *
     * Why This Is Gated:
     *
     * Validation is useful during development, but it should not be treated as
     * a required part of normal verification inference forever.
     *
     * Keeping it behind a flag makes the behavior explicit:
     *
     * - true  → run preprocessing validation before inference
     * - false → skip validation and run the verification pipeline directly
     *
     * Current State:
     *
     * The flag is intentionally set to true while TinyVerify is still in
     * learning/debug mode.
     * ========================================================================
     */
    constexpr bool run_preprocessing_validation = true;

    if (run_preprocessing_validation) {
        if (!validate_preprocessing_color_layout(preprocessor)) {
            std::cerr << "[SYSTEM-ERROR] Preprocessing color/layout validation failed." << std::endl;
            return -1;
        }
    }

    /**
     * ========================================================================
     * STAGE 4 — FACE VERIFIER INITIALIZATION
     * ========================================================================
     *
     * Framework:
     * ONNX Runtime + ArcFace ONNX model
     *
     * FaceVerifier owns the ONNX Runtime session and exposes:
     *
     * - generate_embedding()
     * - compute_similarity()
     * - verify_pair()
     * ========================================================================
     */
    FaceVerifier verifier(
        arcface_model_path
    );

    if (serve) {
        // Keep-loaded mode: one request per stdin line, "image_a<TAB>image_b[<TAB>output_dir]".
        // Errors go to stdout too, so each answer is one ordered block ending in <<END>>.
        std::cerr.rdbuf(std::cout.rdbuf());
        std::cout << "READY" << std::endl;
        std::string line;
        while (std::getline(std::cin, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            const size_t t1 = line.find('\t');
            if (t1 == std::string::npos) {
                std::cerr << "[SYSTEM-ERROR] Bad request: expected image_a<TAB>image_b" << std::endl;
            } else {
                const size_t t2 = line.find('\t', t1 + 1);
                const std::string a = line.substr(0, t1);
                const std::string b = line.substr(t1 + 1, t2 == std::string::npos ? std::string::npos : t2 - t1 - 1);
                const std::filesystem::path out =
                    t2 == std::string::npos ? std::filesystem::path() : std::filesystem::path(line.substr(t2 + 1));
                try {
                    compare_pair(a, b, out, detector, preprocessor, verifier);
                } catch (const std::exception& e) {
                    std::cerr << "[SYSTEM-ERROR] " << e.what() << std::endl;
                }
            }
            std::cout << "<<END>>" << std::endl;
        }
        return 0;
    }

    if (!compare_pair(image_a_path, image_b_path, output_dir, detector, preprocessor, verifier)) {
        return -1;
    }

    std::cout << "Program exited successfully with code 0." << std::endl;

    /**
     * ========================================================================
     * STAGE 9 — SUCCESSFUL PROGRAM EXIT
     * ========================================================================
     */
    return 0;
}
catch (const std::exception& e) {
    std::cerr << "[SYSTEM-ERROR] " << e.what() << std::endl;
    return -1;
}