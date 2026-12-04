/**
 * Visual Testing with OpenCV - Java Demo
 * Demonstrates three core techniques: basic comparison, preprocessing, and template matching.
 *
 * Requirements:
 *   Maven dependency: org.opencv:opencv-java:4.8.0
 *   System property: java.library.path pointing to opencv native libs
 *     Example: -Djava.library.path=/usr/local/Cellar/opencv/4.8.0/lib
 *
 * Usage:
 *   mvn compile
 *   mvn exec:java -Dexec.mainClass="VisualTestingDemo" \
 *     -Dexec.args="-Djava.library.path=/path/to/opencv/lib"
 */

import org.opencv.core.*;
import org.opencv.core.Core.MinMaxLocResult;
import org.opencv.imgproc.Imgproc;
import org.opencv.imgcodecs.Imgcodecs;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;


public class VisualTestingDemo {

    static {
        // Load native OpenCV library
        System.loadLibrary(Core.NATIVE_LIBRARY_NAME);
    }

    private final String testImagesDir;

    public VisualTestingDemo(String testImagesDir) {
        this.testImagesDir = testImagesDir;
        ensureTestImagesExist();
    }

    /**
     * Create sample test images if they don't exist.
     */
    private void ensureTestImagesExist() {
        Path dir = Paths.get(testImagesDir);
        try {
            Files.createDirectories(dir);
        } catch (Exception e) {
            System.err.println("Error creating test images directory: " + e.getMessage());
        }

        // Create baseline image (dark blue background with white button)
        Path baselinePath = dir.resolve("baseline.png");
        if (!Files.exists(baselinePath)) {
            Mat baseline = Mat.zeros(400, 600, CvType.CV_8UC3);
            baseline.setTo(new Scalar(100, 100, 100)); // Dark blue background
            Imgproc.rectangle(baseline, new Point(100, 100), new Point(300, 150),
                    new Scalar(255, 255, 255), -1); // White button
            Imgproc.putText(baseline, "Click Me", new Point(130, 135),
                    Imgproc.FONT_HERSHEY_SIMPLEX, 0.8, new Scalar(0, 0, 0), 2);
            Imgcodecs.imwrite(baselinePath.toString(), baseline);
            System.out.println("✓ Created baseline image: " + baselinePath);
        }

        // Create current image (similar with slight variations)
        Path currentPath = dir.resolve("current.png");
        if (!Files.exists(currentPath)) {
            Mat baseline = Imgcodecs.imread(baselinePath.toString());
            Mat current = baseline.clone();

            // Apply slight variations
            Imgproc.rectangle(current, new Point(102, 101), new Point(298, 151),
                    new Scalar(250, 250, 250), -1);

            // Add minimal Gaussian noise
            Mat noise = new Mat(current.size(), current.type());
            Core.randn(noise, 0, 3); // Mean 0, StdDev 3
            Core.add(current, noise, current);

            Imgcodecs.imwrite(currentPath.toString(), current);
            System.out.println("✓ Created current image: " + currentPath);
        }

        // Create template image (button to find)
        Path templatePath = dir.resolve("button_template.png");
        if (!Files.exists(templatePath)) {
            Mat template = Mat.zeros(60, 220, CvType.CV_8UC3);
            template.setTo(new Scalar(100, 100, 100));
            Imgproc.rectangle(template, new Point(0, 0), new Point(220, 60),
                    new Scalar(255, 255, 255), -1);
            Imgproc.putText(template, "Click Me", new Point(30, 40),
                    Imgproc.FONT_HERSHEY_SIMPLEX, 0.8, new Scalar(0, 0, 0), 2);
            Imgcodecs.imwrite(templatePath.toString(), template);
            System.out.println("✓ Created template image: " + templatePath);
        }
    }

    /**
     * SLIDE 8: Demonstrate basic pixel diffing and tolerance thresholds.
     * Shows SAD, MSE metrics and applies tolerance decision.
     */
    public void demoBasicDiff() {
        System.out.println("\n" + "=".repeat(70));
        System.out.println("DEMO 1: BASIC PIXEL DIFFING & TOLERANCE (Slide 8)");
        System.out.println("=".repeat(70));

        Path baselineFile = Paths.get(testImagesDir, "baseline.png");
        Path currentFile = Paths.get(testImagesDir, "current.png");

        Mat baseline = Imgcodecs.imread(baselineFile.toString());
        Mat current = Imgcodecs.imread(currentFile.toString());

        if (baseline.empty() || current.empty()) {
            System.out.println("✗ Error: Could not load baseline or current images.");
            return;
        }

        // Ensure same dimensions
        if (!baseline.size().equals(current.size())) {
            System.out.println("⚠ Resizing current to match baseline dimensions");
            Imgproc.resize(current, current, baseline.size());
        }

        // Method 1: Absolute Difference (Sum of Absolute Differences - SAD)
        Mat diff = new Mat();
        Core.absdiff(baseline, current, diff);

        // Convert to 64-bit for accurate summation
        Mat diff64 = new Mat();
        diff.convertTo(diff64, CvType.CV_64F);

        Scalar sumDiff = Core.sumElems(diff64);
        double sad = sumDiff.val[0] + sumDiff.val[1] + sumDiff.val[2];

        double maxPossibleSad = baseline.rows() * baseline.cols() * 3 * 255.0;
        double sadPercentage = (sad / maxPossibleSad) * 100.0;

        // Method 2: Mean Squared Error (MSE)
        Mat diff_sq = new Mat();
        Core.multiply(diff, diff, diff_sq);
        diff_sq.convertTo(diff_sq, CvType.CV_64F);
        Scalar sumDiffSq = Core.sumElems(diff_sq);
        double mse = (sumDiffSq.val[0] + sumDiffSq.val[1] + sumDiffSq.val[2]) /
                (baseline.rows() * baseline.cols());

        // Method 3: Structural Similarity (simplified SSIM)
        double ssim = computeSSIM(baseline, current);

        // Output metrics
        System.out.println("\nComparison Metrics:");
        System.out.printf("  Sum of Absolute Differences (SAD):   %.0f%n", sad);
        System.out.printf("  SAD as %% of max possible:             %.2f%%%n", sadPercentage);
        System.out.printf("  Mean Squared Error (MSE):             %.2f%n", mse);
        System.out.printf("  Structural Similarity Index (SSIM):   %.4f (1.0 = identical)%n", ssim);

        // Apply tolerance decision
        double tolerancePercent = 5.0;
        double matchPercentage = 100.0 - sadPercentage;

        System.out.println("\nTolerance Decision:");
        System.out.printf("  Allowed variance:                      %.1f%%%n", tolerancePercent);
        System.out.printf("  Observed variance:                     %.2f%%%n", sadPercentage);
        System.out.printf("  Match percentage:                      %.2f%%%n", matchPercentage);

        if (sadPercentage <= tolerancePercent) {
            System.out.println("  ✓ PASS: Images match within tolerance");
        } else {
            System.out.println("  ✗ FAIL: Images differ beyond tolerance");
        }

        // Save difference visualization
        Mat diffNormalized = new Mat();
        Core.normalize(diff, diffNormalized, 0, 255, Core.NORM_MINMAX);

        Mat diff8U = new Mat();
        diffNormalized.convertTo(diff8U, CvType.CV_8U);

        Mat diffVis = new Mat();
        Imgproc.applyColorMap(diff8U, diffVis, Imgproc.COLORMAP_JET);

        Imgcodecs.imwrite(Paths.get(testImagesDir, "diff_visualization.png").toString(), diffVis);
        System.out.println("\n✓ Difference visualization saved: " + testImagesDir + "/diff_visualization.png");
    }

    /**
     * SLIDE 9: Demonstrate grayscale conversion and Gaussian blur
     * for handling noise and color variance.
     */
    public void demoPreprocessing() {
        System.out.println("\n" + "=".repeat(70));
        System.out.println("DEMO 2: PREPROCESSING - GRAYSCALE & GAUSSIAN BLUR (Slide 9)");
        System.out.println("=".repeat(70));

        Path baselineFile = Paths.get(testImagesDir, "baseline.png");
        Path currentFile = Paths.get(testImagesDir, "current.png");

        Mat baseline = Imgcodecs.imread(baselineFile.toString());
        Mat current = Imgcodecs.imread(currentFile.toString());

        if (baseline.empty() || current.empty()) {
            System.out.println("✗ Error: Could not load baseline or current images.");
            return;
        }

        if (!baseline.size().equals(current.size())) {
            Imgproc.resize(current, current, baseline.size());
        }

        // Step 1: Original comparison (color)
        System.out.println("\n1. ORIGINAL COMPARISON (Color, all 3 channels):");
        double ssimOriginal = computeSSIM(baseline, current);
        System.out.printf("   SSIM Score: %.4f%n", ssimOriginal);

        // Step 2: Grayscale conversion
        System.out.println("\n2. AFTER GRAYSCALE CONVERSION:");
        Mat baselineGray = new Mat();
        Mat currentGray = new Mat();
        Imgproc.cvtColor(baseline, baselineGray, Imgproc.COLOR_BGR2GRAY);
        Imgproc.cvtColor(current, currentGray, Imgproc.COLOR_BGR2GRAY);

        double ssimGray = computeSSIM(baselineGray, currentGray);
        System.out.println("   Data reduction: 3 channels → 1 channel (3× smaller)");
        System.out.printf("   SSIM Score (Grayscale): %.4f%n", ssimGray);

        // Step 3: Apply Gaussian Blur
        System.out.println("\n3. AFTER GAUSSIAN BLUR (5×5 kernel, σ=1.0):");
        Mat baselineBlurred = new Mat();
        Mat currentBlurred = new Mat();
        Imgproc.GaussianBlur(baselineGray, baselineBlurred, new Size(5, 5), 1.0);
        Imgproc.GaussianBlur(currentGray, currentBlurred, new Size(5, 5), 1.0);

        double ssimBlur = computeSSIM(baselineBlurred, currentBlurred);
        System.out.println("   High-frequency noise suppressed");
        System.out.printf("   SSIM Score (Blurred): %.4f%n", ssimBlur);

        // Summary
        System.out.printf("\n   Improvement: %+.4f (higher = more stable)%n", ssimBlur - ssimOriginal);
        System.out.println("   ✓ Preprocessing reduces false negatives from noise");

        // Save pipeline visualization
        Mat baselineBlurBGR = new Mat();
        Imgproc.cvtColor(baselineBlurred, baselineBlurBGR, Imgproc.COLOR_GRAY2BGR);
        Mat baselineGrayBGR = new Mat();
        Imgproc.cvtColor(baselineGray, baselineGrayBGR, Imgproc.COLOR_GRAY2BGR);

        Mat pipeline = new Mat(baselineGray.rows(), baselineGray.cols() * 2, CvType.CV_8UC3);
        Mat left = pipeline.colRange(0, baselineGray.cols());
        Mat right = pipeline.colRange(baselineGray.cols(), baselineGray.cols() * 2);
        baselineGrayBGR.copyTo(left);
        baselineBlurBGR.copyTo(right);

        Imgcodecs.imwrite(Paths.get(testImagesDir, "preprocessing_pipeline.png").toString(), pipeline);
        System.out.println("\n✓ Pipeline visualization saved: " + testImagesDir + "/preprocessing_pipeline.png");
    }

    /**
     * SLIDE 10: Demonstrate template matching to find a sub-image
     * within a larger screenshot and draw bounding box.
     */
    public void demoTemplateMatching() {
        System.out.println("\n" + "=".repeat(70));
        System.out.println("DEMO 3: TEMPLATE MATCHING - FIND & LOCALIZE (Slide 10)");
        System.out.println("=".repeat(70));

        Path screenshotFile = Paths.get(testImagesDir, "current.png");
        Path templateFile = Paths.get(testImagesDir, "button_template.png");

        Mat screenshot = Imgcodecs.imread(screenshotFile.toString());
        Mat template = Imgcodecs.imread(templateFile.toString());

        if (screenshot.empty() || template.empty()) {
            System.out.println("✗ Error: Could not load screenshot or template images.");
            return;
        }

        System.out.println("\nSearching for template in screenshot...");
        System.out.printf("  Screenshot dimensions: %d x %d%n", screenshot.rows(), screenshot.cols());
        System.out.printf("  Template dimensions:   %d x %d%n", template.rows(), template.cols());

        // Convert to grayscale for template matching
        Mat screenshotGray = new Mat();
        Mat templateGray = new Mat();
        Imgproc.cvtColor(screenshot, screenshotGray, Imgproc.COLOR_BGR2GRAY);
        Imgproc.cvtColor(template, templateGray, Imgproc.COLOR_BGR2GRAY);

        // Perform template matching using normalized cross-correlation
        Mat result = new Mat();
        Imgproc.matchTemplate(screenshotGray, templateGray, result, Imgproc.TM_CCORR_NORMED);

        // Find best match location
        MinMaxLocResult mmr = Core.minMaxLoc(result);
        Point topLeft = mmr.maxLoc;
        Point bottomRight = new Point(topLeft.x + template.cols(), topLeft.y + template.rows());
        double confidence = mmr.maxVal;

        System.out.println("\nMatch Result:");
        System.out.printf("  Best match location (top-left):  (%.0f, %.0f)%n", topLeft.x, topLeft.y);
        System.out.printf("  Bounding box (bottom-right):     (%.0f, %.0f)%n", bottomRight.x, bottomRight.y);
        System.out.printf("  Confidence score (0-1):          %.4f%n", confidence);

        // Apply confidence threshold (typically 80% = 0.8)
        double confidenceThreshold = 0.80;

        if (confidence >= confidenceThreshold) {
            System.out.printf("  ✓ MATCH FOUND (confidence %.1f%% > threshold %.0f%%)%n",
                    confidence * 100, confidenceThreshold * 100);

            // Draw bounding box on output
            Mat output = screenshot.clone();
            Imgproc.rectangle(output, topLeft, bottomRight, new Scalar(0, 0, 255), 3); // Red box
            String matchText = String.format("Match: %.2f%%", confidence * 100);
            Imgproc.putText(output, matchText,
                    new Point(topLeft.x, topLeft.y - 10),
                    Imgproc.FONT_HERSHEY_SIMPLEX, 0.7, new Scalar(0, 0, 255), 2);

            // Save output with bounding box
            Imgcodecs.imwrite(Paths.get(testImagesDir, "template_match_result.png").toString(), output);
            System.out.println("\n✓ Result saved with bounding box: " + testImagesDir + "/template_match_result.png");
        } else {
            System.out.printf("  ✗ NO MATCH (confidence %.1f%% < threshold %.0f%%)%n",
                    confidence * 100, confidenceThreshold * 100);
        }

        // Correlation map statistics
        System.out.println("\nCorrelation Map Statistics:");
        MinMaxLocResult resultStats = Core.minMaxLoc(result);
        System.out.printf("  Min correlation:  %.4f%n", resultStats.minVal);
        System.out.printf("  Max correlation:  %.4f%n", resultStats.maxVal);

        Mat resultMean = new Mat(1, 1, CvType.CV_64F);
        Core.mean(result);
        System.out.printf("  Mean correlation: %.4f%n", Core.mean(result).val[0]);
    }

    /**
     * Compute Structural Similarity Index (SSIM) between two images.
     * Simplified version for demonstration.
     */
    private double computeSSIM(Mat img1, Mat img2) {
        // For simplicity, use cross-correlation as a proxy for SSIM
        // Full SSIM would require more complex computation

        if (img1.channels() == 3) {
            Mat gray1 = new Mat(), gray2 = new Mat();
            Imgproc.cvtColor(img1, gray1, Imgproc.COLOR_BGR2GRAY);
            Imgproc.cvtColor(img2, gray2, Imgproc.COLOR_BGR2GRAY);
            img1 = gray1;
            img2 = gray2;
        }

        Mat img1F = new Mat(), img2F = new Mat();
        img1.convertTo(img1F, CvType.CV_32F);
        img2.convertTo(img2F, CvType.CV_32F);

        // Normalize
        Core.normalize(img1F, img1F, 0, 1, Core.NORM_MINMAX);
        Core.normalize(img2F, img2F, 0, 1, Core.NORM_MINMAX);

        // Compute cross-correlation (correlation coefficient)
        Mat result = new Mat();
        Imgproc.matchTemplate(img1F, img2F, result, Imgproc.TM_CCORR_NORMED);
        double maxCorr = Core.minMaxLoc(result).maxVal;
        return Math.max(0, Math.min(1, maxCorr)); // Clamp to [0, 1]
    }

    /**
     * Run all three demonstrations sequentially.
     */
    public void runAllDemos() {
        System.out.println("\n" + "#".repeat(70));
        System.out.println("# VISUAL TESTING WITH OPENCV - FULL DEMONSTRATION");
        System.out.println("#".repeat(70));

        demoBasicDiff();
        demoPreprocessing();
        demoTemplateMatching();

        System.out.println("\n" + "#".repeat(70));
        System.out.println("# DEMONSTRATION COMPLETE");
        System.out.println("#".repeat(70));
        System.out.println("\nAll output images saved to: " + testImagesDir + "/");
        System.out.println("View the saved PNG files to see visual results.");
    }

    public static void main(String[] args) {
        VisualTestingDemo demo = new VisualTestingDemo("./test-images");
        demo.runAllDemos();
    }
}
