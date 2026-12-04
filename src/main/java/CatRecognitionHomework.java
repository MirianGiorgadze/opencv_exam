import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.Arrays;
import java.util.List;

import org.opencv.core.Core;
import org.opencv.core.Core.MinMaxLocResult;
import org.opencv.core.CvType;
import org.opencv.core.Mat;
import org.opencv.core.Point;
import org.opencv.core.Scalar;
import org.opencv.core.Size;
import org.opencv.geometry.Geometry;
import org.opencv.imgcodecs.Imgcodecs;
import org.opencv.imgproc.Imgproc;

public class CatRecognitionHomework {

    static {
        System.loadLibrary(Core.NATIVE_LIBRARY_NAME);
    }

    private static final String HOMEWORK_DIR = "test-images/homework";
    private static final String MATCHES_DIR = "test-images/homework/matches";

    public static class ComparisonResult {
        public final double matchPercentage;
        public final boolean isMatch;

        public ComparisonResult(double matchPercentage, boolean isMatch) {
            this.matchPercentage = matchPercentage;
            this.isMatch = isMatch;
        }
    }

    public static class TemplateMatchResult {
        public final boolean isFound;
        public final double confidence;
        public final Point location;
        public final double bestScale;

        public TemplateMatchResult(boolean isFound, double confidence, Point location, double bestScale) {
            this.isFound = isFound;
            this.confidence = confidence;
            this.location = location;
            this.bestScale = bestScale;
        }
    }

    public static class FullTestResult {
        public final boolean isSameCat;
        public final String techniqueUsed;
        public final double confidence; // 0.0 - 1.0
        public final double scaleUsed;
        public final Point matchLocation;

        public FullTestResult(boolean isSameCat, String techniqueUsed, double confidence, double scaleUsed, Point matchLocation) {
            this.isSameCat = isSameCat;
            this.techniqueUsed = techniqueUsed;
            this.confidence = confidence;
            this.scaleUsed = scaleUsed;
            this.matchLocation = matchLocation;
        }
    }

    private static Mat toGray(Mat src) {
        Mat gray = new Mat();
        if (src.channels() > 1) {
            Imgproc.cvtColor(src, gray, Imgproc.COLOR_BGR2GRAY);
        } else {
            gray = src.clone();
        }
        return gray;
    }

    /**
     * Task 1: Basic pixel diffing using Sum of Absolute Differences (SAD).
     */
    public static ComparisonResult compareBasic(String img1Path, String img2Path, double tolerancePercent) {
        Mat img1 = Imgcodecs.imread(img1Path);
        Mat img2 = Imgcodecs.imread(img2Path);

        if (img1.empty() || img2.empty()) {
            System.out.println("  [!] Could not read one of the images: " + img1Path + " | " + img2Path);
            return new ComparisonResult(0.0, false);
        }

        if (!img1.size().equals(img2.size()) || img1.channels() != img2.channels()) {
            return new ComparisonResult(0.0, false);
        }

        Mat diff = new Mat();
        Core.absdiff(img1, img2, diff);

        Mat diff64 = new Mat();
        diff.convertTo(diff64, CvType.CV_64F);

        Scalar sumDiff = Core.sumElems(diff64);
        double sad = 0.0;
        for (int i = 0; i < img1.channels(); i++) {
            sad += sumDiff.val[i];
        }

        double maxPossible = (double) img1.rows() * img1.cols() * img1.channels() * 255.0;
        double variancePercent = (sad / maxPossible) * 100.0;
        double matchPercent = Math.max(0.0, 100.0 - variancePercent);
        boolean isMatch = variancePercent <= tolerancePercent;

        return new ComparisonResult(matchPercent, isMatch);
    }

    /**
     * Task 2: Grayscale + Gaussian blur + Min-Max brightness normalization.
     */
    public static Mat preprocessImage(Mat src) {
        Mat gray = toGray(src);

        Mat blurred = new Mat();
        Imgproc.GaussianBlur(gray, blurred, new Size(5, 5), 1.0);

        Mat normalized = new Mat();
        Core.normalize(blurred, normalized, 0, 255, Core.NORM_MINMAX);

        Mat result8U = new Mat();
        normalized.convertTo(result8U, CvType.CV_8U);

        return result8U;
    }

    /**
     * Task 2: Compare two images after preprocessing.
     */
    public static ComparisonResult compareWithPreprocessing(String img1Path, String img2Path, double tolerancePercent) {
        Mat img1 = Imgcodecs.imread(img1Path);
        Mat img2 = Imgcodecs.imread(img2Path);

        if (img1.empty() || img2.empty()) {
            System.out.println("  [!] Could not read one of the images: " + img1Path + " | " + img2Path);
            return new ComparisonResult(0.0, false);
        }

        Mat prep1 = preprocessImage(img1);
        Mat prep2 = preprocessImage(img2);

        if (!prep1.size().equals(prep2.size())) {
            return new ComparisonResult(0.0, false);
        }

        Mat diff = new Mat();
        Core.absdiff(prep1, prep2, diff);

        Mat diff64 = new Mat();
        diff.convertTo(diff64, CvType.CV_64F);

        double sad = Core.sumElems(diff64).val[0];
        double maxPossible = (double) prep1.rows() * prep1.cols() * 255.0;
        double variancePercent = (sad / maxPossible) * 100.0;
        double matchPercent = Math.max(0.0, 100.0 - variancePercent);
        boolean isMatch = variancePercent <= tolerancePercent;

        return new ComparisonResult(matchPercent, isMatch);
    }

    /**
     * Task 3a: Single-scale template matching in grayscale.
     */
    public static TemplateMatchResult findTemplateMatch(Mat fullGray, Mat templateGray, double confidenceThreshold) {
        if (fullGray.empty() || templateGray.empty()) {
            return new TemplateMatchResult(false, 0.0, null, 1.0);
        }

        if (templateGray.cols() > fullGray.cols() || templateGray.rows() > fullGray.rows()) {
            return new TemplateMatchResult(false, 0.0, null, 1.0);
        }

        int resultCols = fullGray.cols() - templateGray.cols() + 1;
        int resultRows = fullGray.rows() - templateGray.rows() + 1;
        if (resultCols <= 0 || resultRows <= 0) {
            return new TemplateMatchResult(false, 0.0, null, 1.0);
        }

        Mat result = new Mat(resultRows, resultCols, CvType.CV_32FC1);
        Imgproc.matchTemplate(fullGray, templateGray, result, Imgproc.TM_CCORR_NORMED);

        MinMaxLocResult mmr = Core.minMaxLoc(result);
        double confidence = mmr.maxVal;
        boolean isFound = confidence >= confidenceThreshold;
        Point location = isFound ? mmr.maxLoc : null;

        return new TemplateMatchResult(isFound, confidence, location, 1.0);
    }

    /**
     * Task 3b: Multi-scale template matching across multiple scales.
     */
    public static TemplateMatchResult findMultiScaleMatch(
        String fullImagePath,
        String templatePath,
        double[] scales,
        double confidenceThreshold
    ) {
        Mat fullImg = Imgcodecs.imread(fullImagePath);
        Mat templateImg = Imgcodecs.imread(templatePath);

        if (fullImg.empty() || templateImg.empty()) {
            System.out.println("  [!] Could not read image: " + fullImagePath + " or " + templatePath);
            return new TemplateMatchResult(false, 0.0, null, 1.0);
        }

        return runMultiScaleOnGray(toGray(fullImg), toGray(templateImg), scales, confidenceThreshold);
    }

    private static TemplateMatchResult runMultiScaleOnGray(
        Mat fullGray,
        Mat baseTemplateGray,
        double[] scales,
        double confidenceThreshold
    ) {
        long fullArea = (long) fullGray.rows() * fullGray.cols();
        long tplArea = (long) baseTemplateGray.rows() * baseTemplateGray.cols();
        if (tplArea > fullArea) {
            Mat tmp = fullGray;
            fullGray = baseTemplateGray;
            baseTemplateGray = tmp;
        }

        double bestConfidence = 0.0;
        Point bestLocation = null;
        double bestScale = 1.0;

        for (double scale : scales) {
            int newWidth = (int) Math.round(baseTemplateGray.cols() * scale);
            int newHeight = (int) Math.round(baseTemplateGray.rows() * scale);

            if (newWidth <= 0 || newHeight <= 0 || newWidth > fullGray.cols() || newHeight > fullGray.rows()) {
                continue;
            }

            Mat scaledTemplate = new Mat();
            Size targetSize = new Size(newWidth, newHeight);
            int interpolation = scale < 1.0 ? Imgproc.INTER_AREA : Imgproc.INTER_CUBIC;
            Imgproc.resize(baseTemplateGray, scaledTemplate, targetSize, 0, 0, interpolation);

            TemplateMatchResult current = findTemplateMatch(fullGray, scaledTemplate, confidenceThreshold);
            if (current.confidence > bestConfidence) {
                bestConfidence = current.confidence;
                bestLocation = current.location;
                bestScale = scale;
            }
        }

        boolean found = bestConfidence >= confidenceThreshold;
        return new TemplateMatchResult(found, bestConfidence, found ? bestLocation : null, bestScale);
    }

    /**
     * Bonus 1: Try template matching across flipped versions of the candidate image.
     */
    public static TemplateMatchResult findMatchWithFlips(
        String fullImagePath,
        String templatePath,
        double[] scales,
        double confidenceThreshold
    ) {
        Mat fullImg = Imgcodecs.imread(fullImagePath);
        Mat templateImg = Imgcodecs.imread(templatePath);
        if (fullImg.empty() || templateImg.empty()) {
            return new TemplateMatchResult(false, 0.0, null, 1.0);
        }

        Mat fullGray = toGray(fullImg);
        Mat baseTplGray = toGray(templateImg);

        int[] flipCodes = {1, 0, -1};
        TemplateMatchResult best = new TemplateMatchResult(false, 0.0, null, 1.0);

        for (int flipCode : flipCodes) {
            Mat flippedTpl = new Mat();
            Core.flip(baseTplGray, flippedTpl, flipCode);

            TemplateMatchResult current = runMultiScaleOnGray(fullGray, flippedTpl, scales, confidenceThreshold);
            if (current.confidence > best.confidence) {
                best = current;
            }
        }

        return new TemplateMatchResult(best.confidence >= confidenceThreshold, best.confidence, best.location, best.bestScale);
    }

    /**
     * Bonus 2: Rotate candidate image across angles and run multi-scale template matching.
     */
    public static TemplateMatchResult findMatchWithRotation(
        String fullImagePath,
        String templatePath,
        double[] angles,
        double[] scales,
        double confidenceThreshold
    ) {
        Mat fullImg = Imgcodecs.imread(fullImagePath);
        Mat templateImg = Imgcodecs.imread(templatePath);
        if (fullImg.empty() || templateImg.empty()) {
            return new TemplateMatchResult(false, 0.0, null, 1.0);
        }

        Mat fullGray = toGray(fullImg);
        Mat baseGray = toGray(templateImg);
        TemplateMatchResult best = new TemplateMatchResult(false, 0.0, null, 1.0);

        for (double angle : angles) {
            Mat rotated = rotateMat(baseGray, angle);
            TemplateMatchResult current = runMultiScaleOnGray(fullGray, rotated, scales, confidenceThreshold);
            if (current.confidence > best.confidence) {
                best = current;
            }
        }

        return new TemplateMatchResult(best.confidence >= confidenceThreshold, best.confidence, best.location, best.bestScale);
    }

    private static Mat rotateMat(Mat src, double angleDegrees) {
        Point center = new Point(src.cols() / 2.0, src.rows() / 2.0);
        Mat rotMatrix = Geometry.getRotationMatrix2D(center, angleDegrees, 1.0);

        double radians = Math.toRadians(angleDegrees);
        double cos = Math.abs(Math.cos(radians));
        double sin = Math.abs(Math.sin(radians));
        int newW = (int) Math.round(src.cols() * cos + src.rows() * sin);
        int newH = (int) Math.round(src.cols() * sin + src.rows() * cos);

        rotMatrix.put(0, 2, rotMatrix.get(0, 2)[0] + (newW / 2.0 - center.x));
        rotMatrix.put(1, 2, rotMatrix.get(1, 2)[0] + (newH / 2.0 - center.y));

        Mat dst = new Mat();
        Imgproc.warpAffine(
            src,
            dst,
            rotMatrix,
            new Size(newW, newH),
            Imgproc.INTER_LINEAR,
            Core.BORDER_REPLICATE,
            new Scalar(0)
        );
        return dst;
    }

    /**
     * Bonus 3: Draw bounding box on candidate image (or baseline if candidate is smaller) and save.
     */
    public static void saveMatchVisualization(
        String baselinePath,
        String candidatePath,
        Point topLeft,
        double scaleUsed,
        String outputPath
    ) {
        if (topLeft == null) {
            return;
        }
        Mat baseImg = Imgcodecs.imread(baselinePath);
        Mat candImg = Imgcodecs.imread(candidatePath);
        if (baseImg.empty() || candImg.empty()) {
            return;
        }

        long baseArea = (long) baseImg.rows() * baseImg.cols();
        long candArea = (long) candImg.rows() * candImg.cols();

        Mat canvas = (candArea >= baseArea) ? candImg.clone() : baseImg.clone();
        Mat boxSource = (candArea >= baseArea) ? baseImg : candImg;

        int boxW = (int) Math.round(boxSource.cols() * scaleUsed);
        int boxH = (int) Math.round(boxSource.rows() * scaleUsed);

        int x1 = Math.max(0, (int) Math.round(topLeft.x));
        int y1 = Math.max(0, (int) Math.round(topLeft.y));
        int x2 = Math.min(canvas.cols() - 1, x1 + boxW);
        int y2 = Math.min(canvas.rows() - 1, y1 + boxH);

        Imgproc.rectangle(canvas, new Point(x1, y1), new Point(x2, y2), new Scalar(0, 255, 0), 3);

        try {
            Path outDir = Paths.get(outputPath).getParent();
            if (outDir != null) {
                Files.createDirectories(outDir);
            }
            Imgcodecs.imwrite(outputPath, canvas);
        } catch (IOException e) {
            System.out.println("  [!] Failed to save visualization: " + e.getMessage());
        }
    }

    /**
     * Task 4 + Bonus: Full visual testing pipeline.
     */
    public static FullTestResult fullVisualTest(String baselinePath, String testImagePath) {
        Mat baseline = Imgcodecs.imread(baselinePath);
        Mat candidate = Imgcodecs.imread(testImagePath);

        if (baseline.empty() || candidate.empty()) {
            return new FullTestResult(false, "missing_image", 0.0, 1.0, null);
        }

        // Step 1: Preprocessed pixel diffing for same-size images
        ComparisonResult prepResult = compareWithPreprocessing(baselinePath, testImagePath, 15.0);
        if (prepResult.isMatch) {
            return new FullTestResult(true, "pixel_diff_preprocessed", prepResult.matchPercentage / 100.0, 1.0, null);
        }

        double[] scales = {0.5, 0.75, 1.0, 1.25, 1.5};

        // Step 2: Multi-scale template matching
        TemplateMatchResult tplResult = findMultiScaleMatch(baselinePath, testImagePath, scales, 0.70);
        if (tplResult.isFound) {
            return new FullTestResult(true, "multi_scale_template", tplResult.confidence, tplResult.bestScale, tplResult.location);
        }

        // Bonus Step 3: Flip-aware template matching
        TemplateMatchResult flipResult = findMatchWithFlips(baselinePath, testImagePath, scales, 0.70);
        if (flipResult.isFound) {
            return new FullTestResult(true, "flip_template", flipResult.confidence, flipResult.bestScale, flipResult.location);
        }

        // Bonus Step 4: Rotation-aware template matching
        double[] angles = {-20.0, -15.0, -10.0, -5.0, 5.0, 10.0, 15.0, 20.0};
        TemplateMatchResult rotResult = findMatchWithRotation(baselinePath, testImagePath, angles, scales, 0.70);
        if (rotResult.isFound) {
            return new FullTestResult(true, "rotation_template", rotResult.confidence, rotResult.bestScale, rotResult.location);
        }

        double bestFallback = Math.max(
            prepResult.matchPercentage / 100.0,
            Math.max(tplResult.confidence, Math.max(flipResult.confidence, rotResult.confidence))
        );
        return new FullTestResult(false, "no_match", bestFallback, 1.0, null);
    }

    private static void printComparison(String label, String name, ComparisonResult res) {
        String status = res.isMatch ? "PASS" : "FAIL";
        System.out.printf("  %-26s -> Match: %6.2f%% [%s]%n", name + " (" + label + ")", res.matchPercentage, status);
    }

    public static void main(String[] args) {
        String baselinePath = Paths.get(HOMEWORK_DIR, "cat_01_original.jpg").toString();

        List<String> easyAndMedium = Arrays.asList(
            "cat_01_original.jpg",
            "cat_06_grayscale.jpg",
            "cat_02_blurred.jpg",
            "cat_07_dark.jpg",
            "cat_08_bright.jpg",
            "cat_09_noisy.jpg",
            "cat_10_compressed.jpg"
        );

        List<String> hardCandidates = Arrays.asList(
            "cat_03_small.jpg",
            "cat_04_large.jpg",
            "cat_05_rotated.jpg",
            "cat_11_cropped.jpg",
            "cat_12_flipped.jpg"
        );

        List<String> all14Images = Arrays.asList(
            "cat_01_original.jpg",
            "cat_02_blurred.jpg",
            "cat_03_small.jpg",
            "cat_04_large.jpg",
            "cat_05_rotated.jpg",
            "cat_06_grayscale.jpg",
            "cat_07_dark.jpg",
            "cat_08_bright.jpg",
            "cat_09_noisy.jpg",
            "cat_10_compressed.jpg",
            "cat_11_cropped.jpg",
            "cat_12_flipped.jpg",
            "cat_13_combined.jpg",
            "cat_14_realistic.jpg"
        );

        System.out.println("=== TASK 1: BASIC PIXEL DIFFING (tolerance = 5.0%) ===");
        for (String name : easyAndMedium) {
            printComparison("basic", name, compareBasic(baselinePath, Paths.get(HOMEWORK_DIR, name).toString(), 5.0));
        }

        System.out.println("\n=== TASK 2: PREPROCESSING + BRIGHTNESS NORMALIZATION (tolerance = 15.0%) ===");
        for (String name : easyAndMedium) {
            printComparison("preprocessed", name, compareWithPreprocessing(baselinePath, Paths.get(HOMEWORK_DIR, name).toString(), 15.0));
        }

        System.out.println("\n=== TASK 3: MULTI-SCALE TEMPLATE MATCHING (threshold = 0.70) ===");
        double[] scales = {0.5, 0.75, 1.0, 1.25, 1.5};
        for (String name : hardCandidates) {
            TemplateMatchResult res = findMultiScaleMatch(baselinePath, Paths.get(HOMEWORK_DIR, name).toString(), scales, 0.70);
            System.out.printf(
                "  %-22s -> %-4s | Confidence: %6.2f%% | Scale: %4.2f | Loc: %s%n",
                name,
                res.isFound ? "PASS" : "FAIL",
                res.confidence * 100.0,
                res.bestScale,
                res.location != null ? res.location.toString() : "N/A"
            );
        }

        System.out.println("\n=== TASK 4 + BONUS: FULL VISUAL TESTING SUITE (ALL 14 IMAGES) ===");
        System.out.println("====================================================================================");
        int passedCount = 0;
        for (String name : all14Images) {
            String testPath = Paths.get(HOMEWORK_DIR, name).toString();
            if (!Files.exists(Paths.get(testPath))) {
                System.out.printf("  %-24s -> MISSING FILE%n", name);
                continue;
            }
            FullTestResult res = fullVisualTest(baselinePath, testPath);
            if (res.isSameCat) {
                passedCount++;
                if (res.techniqueUsed.contains("template") && res.matchLocation != null) {
                    String outFile = Paths.get(MATCHES_DIR, "box_" + name).toString();
                    saveMatchVisualization(baselinePath, testPath, res.matchLocation, res.scaleUsed, outFile);
                }
            }
            System.out.printf(
                "  %-24s -> %-9s | Conf: %6.2f%% | Tech: %-24s | Scale: %4.2f%n",
                name,
                res.isSameCat ? "SAME CAT" : "DIFFERENT",
                res.confidence * 100.0,
                res.techniqueUsed,
                res.scaleUsed
            );
        }
        System.out.println("====================================================================================");
        System.out.printf("Summary: %d / %d images recognized as SAME CAT%n", passedCount, all14Images.size());
        System.out.println("Bounding box visualizations saved to: " + MATCHES_DIR);
    }
}