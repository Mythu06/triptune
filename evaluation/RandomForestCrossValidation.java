import java.awt.BasicStroke;
import java.awt.Color;
import java.awt.Font;
import java.awt.Graphics2D;
import java.awt.RenderingHints;
import java.awt.image.BufferedImage;
import java.io.BufferedWriter;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.sql.Connection;
import java.sql.DriverManager;
import java.sql.PreparedStatement;
import java.sql.ResultSet;
import java.sql.Statement;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Properties;
import java.util.Random;

import javax.imageio.ImageIO;

import weka.classifiers.trees.RandomForest;
import weka.core.Attribute;
import weka.core.DenseInstance;
import weka.core.Instances;

public final class RandomForestCrossValidation {
    private static final int FOLDS = 10;
    private static final int DEFAULT_SEED = 20261229;
    private static final String[] FEATURES = {
        "mood_match_score",
        "pace_compatibility_score",
        "budget_match_score",
        "distance_score",
        "group_score",
        "rating_score"
    };

    private RandomForestCrossValidation() {}

    public static void main(String[] args) throws Exception {
        if (args.length < 2 || args.length > 3) {
            throw new IllegalArgumentException(
                    "Usage: RandomForestCrossValidation <application.properties> <output-directory> [seed]");
        }

        Path propertiesPath = Path.of(args[0]).toAbsolutePath().normalize();
        Path outputDirectory = Path.of(args[1]).toAbsolutePath().normalize();
        int seed = args.length == 3 ? Integer.parseInt(args[2]) : DEFAULT_SEED;
        Files.createDirectories(outputDirectory);

        Properties properties = loadProperties(propertiesPath);
        List<Example> examples = loadInteractions(properties);
        if (examples.size() < FOLDS) {
            throw new IllegalStateException("At least 10 interaction rows are required for 10-fold validation.");
        }

        Instances data = createInstances(examples);
        List<Group> groups = groupByFeatureVector(examples);
        int duplicateRows = examples.size() - groups.size();
        ensureBothClassesSupportTenGroups(groups);
        int[] foldSizes = assignStratifiedGroupFolds(groups, seed);

        long[][] confusion = new long[2][2];
        List<FoldResult> foldResults = new ArrayList<>();
        for (int fold = 0; fold < FOLDS; fold++) {
            Instances train = new Instances(data, data.numInstances());
            Instances test = new Instances(data, foldSizes[fold]);
            for (int i = 0; i < examples.size(); i++) {
                Example example = examples.get(i);
                if (example.group.fold == fold) {
                    test.add(data.instance(i));
                } else {
                    train.add(data.instance(i));
                }
            }

            if (test.numInstances() == 0 || train.numInstances() == 0) {
                throw new IllegalStateException("A cross-validation fold is empty.");
            }

            RandomForest model = new RandomForest();
            model.setSeed(seed + fold);
            model.buildClassifier(train);

            long[][] foldConfusion = new long[2][2];
            for (int i = 0; i < test.numInstances(); i++) {
                int actual = (int) test.instance(i).classValue();
                int predicted = (int) Math.round(model.classifyInstance(test.instance(i)));
                foldConfusion[actual][predicted]++;
                confusion[actual][predicted]++;
            }
            foldResults.add(new FoldResult(fold + 1, test.numInstances(), foldConfusion));
        }

        Metrics metrics = Metrics.from(confusion);
        RandomForest defaultModel = new RandomForest();
        String options = String.join(" ", defaultModel.getOptions());
        writeMetrics(outputDirectory.resolve("metrics.csv"), metrics);
        writeFolds(outputDirectory.resolve("folds.csv"), foldResults);
        writeReport(
                outputDirectory.resolve("evaluation_report.txt"),
                propertiesPath,
                seed,
                examples.size(),
                groups.size(),
                duplicateRows,
                countGroups(groups, 0),
                countGroups(groups, 1),
                options,
                metrics,
                foldResults);
        drawPerformance(outputDirectory.resolve("classification_performance.png"), metrics);
        drawConfusionMatrix(outputDirectory.resolve("confusion_matrix.png"), confusion);

        System.out.println("Read-only PostgreSQL rows evaluated: " + examples.size());
        System.out.println("Unique feature-vector groups: " + groups.size());
        System.out.println("Repeated rows grouped within folds: " + duplicateRows);
        System.out.printf(Locale.ROOT, "Accuracy: %.2f%%%n", metrics.accuracy * 100.0);
        System.out.printf(Locale.ROOT, "Positive-class F1: %.2f%%%n", metrics.positiveF1 * 100.0);
        System.out.println("Results: " + outputDirectory);
    }

    private static Properties loadProperties(Path propertiesPath) throws IOException {
        Properties properties = new Properties();
        try (InputStream input = Files.newInputStream(propertiesPath)) {
            properties.load(input);
        }
        for (String key : List.of(
                "spring.datasource.url",
                "spring.datasource.username",
                "spring.datasource.password")) {
            if (properties.getProperty(key) == null) {
                throw new IllegalArgumentException("Required database setting is missing: " + key);
            }
        }
        return properties;
    }

    private static List<Example> loadInteractions(Properties properties) throws Exception {
        String sql = "SELECT mood_match_score, pace_compatibility_score, budget_match_score, "
                + "distance_score, group_score, rating_score, selected "
                + "FROM public.user_interactions "
                + "ORDER BY mood_match_score, pace_compatibility_score, budget_match_score, "
                + "distance_score, group_score, rating_score, selected";
        Properties credentials = new Properties();
        credentials.setProperty("user", properties.getProperty("spring.datasource.username"));
        credentials.setProperty("password", properties.getProperty("spring.datasource.password"));

        List<Example> examples = new ArrayList<>();
        try (Connection connection = DriverManager.getConnection(
                properties.getProperty("spring.datasource.url"), credentials)) {
            connection.setReadOnly(true);
            connection.setAutoCommit(false);
            try (Statement statement = connection.createStatement()) {
                statement.execute("SET TRANSACTION READ ONLY");
            }
            try (PreparedStatement statement = connection.prepareStatement(sql);
                    ResultSet resultSet = statement.executeQuery()) {
                while (resultSet.next()) {
                    double[] features = new double[FEATURES.length];
                    for (int i = 0; i < FEATURES.length; i++) {
                        features[i] = resultSet.getDouble(i + 1);
                        if (resultSet.wasNull() || !Double.isFinite(features[i])) {
                            throw new IllegalStateException(
                                    "The interaction table contains a null or non-finite feature.");
                        }
                    }
                    double target = resultSet.getDouble(7);
                    if (resultSet.wasNull() || (target != 0.0 && target != 1.0)) {
                        throw new IllegalStateException(
                                "The interaction table contains a null or non-binary target.");
                    }
                    examples.add(new Example(features, (int) target));
                }
            } finally {
                connection.rollback();
            }
        }
        return examples;
    }

    private static Instances createInstances(List<Example> examples) {
        ArrayList<Attribute> attributes = new ArrayList<>();
        for (String feature : FEATURES) {
            attributes.add(new Attribute(toWekaName(feature)));
        }
        ArrayList<String> classValues = new ArrayList<>(List.of("0.0", "1.0"));
        attributes.add(new Attribute("selected", classValues));
        Instances data = new Instances("TripTuneUserInteractions", attributes, examples.size());
        data.setClassIndex(FEATURES.length);
        for (Example example : examples) {
            double[] values = new double[FEATURES.length + 1];
            System.arraycopy(example.features, 0, values, 0, FEATURES.length);
            values[FEATURES.length] = example.label;
            data.add(new DenseInstance(1.0, values));
        }
        return data;
    }

    private static String toWekaName(String name) {
        StringBuilder result = new StringBuilder();
        boolean capitalize = false;
        for (char character : name.toCharArray()) {
            if (character == '_') {
                capitalize = true;
            } else {
                result.append(capitalize ? Character.toUpperCase(character) : character);
                capitalize = false;
            }
        }
        return result.toString();
    }

    private static List<Group> groupByFeatureVector(List<Example> examples) {
        Map<FeatureKey, Group> grouped = new LinkedHashMap<>();
        for (Example example : examples) {
            List<Long> bits = new ArrayList<>(FEATURES.length);
            for (double feature : example.features) {
                bits.add(Double.doubleToLongBits(feature));
            }
            FeatureKey key = new FeatureKey(bits);
            Group group = grouped.get(key);
            if (group == null) {
                group = new Group(example.label);
                grouped.put(key, group);
            } else if (group.label != example.label) {
                throw new IllegalStateException(
                        "An identical feature vector has conflicting target labels; grouped CV is ambiguous.");
            }
            group.examples.add(example);
            example.group = group;
        }
        return new ArrayList<>(grouped.values());
    }

    private static void ensureBothClassesSupportTenGroups(List<Group> groups) {
        int classZeroGroups = countGroups(groups, 0);
        int classOneGroups = countGroups(groups, 1);
        if (classZeroGroups < FOLDS || classOneGroups < FOLDS) {
            throw new IllegalStateException(
                    "Each class needs at least 10 independent feature-vector groups for stratified 10-fold CV.");
        }
    }

    private static int countGroups(List<Group> groups, int label) {
        int count = 0;
        for (Group group : groups) {
            if (group.label == label) {
                count++;
            }
        }
        return count;
    }

    private static int[] assignStratifiedGroupFolds(List<Group> groups, int seed) {
        int[] foldSizes = new int[FOLDS];
        for (int label = 0; label <= 1; label++) {
            List<Group> classGroups = new ArrayList<>();
            for (Group group : groups) {
                if (group.label == label) {
                    classGroups.add(group);
                }
            }
            Random random = new Random(seed + label);
            Collections.shuffle(classGroups, random);
            int[] classFoldSizes = new int[FOLDS];
            for (Group group : classGroups) {
                int smallest = Integer.MAX_VALUE;
                List<Integer> candidates = new ArrayList<>();
                for (int fold = 0; fold < FOLDS; fold++) {
                    if (classFoldSizes[fold] < smallest) {
                        smallest = classFoldSizes[fold];
                        candidates.clear();
                        candidates.add(fold);
                    } else if (classFoldSizes[fold] == smallest) {
                        candidates.add(fold);
                    }
                }
                int fold = candidates.get(random.nextInt(candidates.size()));
                group.fold = fold;
                classFoldSizes[fold] += group.examples.size();
                foldSizes[fold] += group.examples.size();
            }
        }
        return foldSizes;
    }

    private static void writeMetrics(Path path, Metrics metrics) throws IOException {
        try (BufferedWriter writer = Files.newBufferedWriter(path, StandardCharsets.UTF_8)) {
            writer.write("metric,value_percent\n");
            writeMetric(writer, "accuracy", metrics.accuracy);
            writeMetric(writer, "positive_precision", metrics.positivePrecision);
            writeMetric(writer, "positive_recall", metrics.positiveRecall);
            writeMetric(writer, "positive_f1", metrics.positiveF1);
            writeMetric(writer, "weighted_precision", metrics.weightedPrecision);
            writeMetric(writer, "weighted_recall", metrics.weightedRecall);
            writeMetric(writer, "weighted_f1", metrics.weightedF1);
            writer.write("true_negative," + metrics.tn + "\n");
            writer.write("false_positive," + metrics.fp + "\n");
            writer.write("false_negative," + metrics.fn + "\n");
            writer.write("true_positive," + metrics.tp + "\n");
        }
    }

    private static void writeMetric(BufferedWriter writer, String name, double value) throws IOException {
        writer.write(name + "," + String.format(Locale.ROOT, "%.6f", value * 100.0) + "\n");
    }

    private static void writeFolds(Path path, List<FoldResult> folds) throws IOException {
        try (BufferedWriter writer = Files.newBufferedWriter(path, StandardCharsets.UTF_8)) {
            writer.write("fold,test_rows,class_0_rows,class_1_rows,accuracy_percent\n");
            for (FoldResult fold : folds) {
                writer.write(String.format(
                        Locale.ROOT,
                        "%d,%d,%d,%d,%.6f%n",
                        fold.fold,
                        fold.rows,
                        fold.confusion[0][0] + fold.confusion[0][1],
                        fold.confusion[1][0] + fold.confusion[1][1],
                        fold.accuracy() * 100.0));
            }
        }
    }

    private static void writeReport(
            Path path,
            Path propertiesPath,
            int seed,
            int rows,
            int groups,
            int duplicateRows,
            int classZeroGroups,
            int classOneGroups,
            String options,
            Metrics metrics,
            List<FoldResult> folds) throws IOException {
        try (BufferedWriter writer = Files.newBufferedWriter(path, StandardCharsets.UTF_8)) {
            writer.write("TripTune Weka RandomForest cross-validation\n");
            writer.write("Data source: read-only SELECT from public.user_interactions\n");
            writer.write("Configuration file: " + propertiesPath + "\n");
            writer.write("Rows: " + rows + "\n");
            writer.write("Unique exact feature-vector groups: " + groups + "\n");
            writer.write("Repeated rows held together by grouped folds: " + duplicateRows + "\n");
            writer.write("Independent feature-vector groups by class: 0=" + classZeroGroups
                    + ", 1=" + classOneGroups + "\n");
            writer.write("Validation: stratified 10-fold, groups are exact six-feature vectors\n");
            writer.write("Fixed seed: " + seed + " (fold allocation); RandomForest seed = seed + zero-based fold index\n");
            writer.write("RandomForest options (Weka defaults except per-fold seed): " + options + "\n");
            writer.write("Confusion matrix (rows=actual, columns=predicted):\n");
            writer.write("             predicted 0   predicted 1\n");
            writer.write(String.format(Locale.ROOT, "actual 0     %12d   %12d%n", metrics.tn, metrics.fp));
            writer.write(String.format(Locale.ROOT, "actual 1     %12d   %12d%n", metrics.fn, metrics.tp));
            writer.write(String.format(Locale.ROOT, "Accuracy: %.4f%%%n", metrics.accuracy * 100.0));
            writer.write(String.format(Locale.ROOT, "Positive-class precision: %.4f%%%n", metrics.positivePrecision * 100.0));
            writer.write(String.format(Locale.ROOT, "Positive-class recall: %.4f%%%n", metrics.positiveRecall * 100.0));
            writer.write(String.format(Locale.ROOT, "Positive-class F1: %.4f%%%n", metrics.positiveF1 * 100.0));
            writer.write(String.format(Locale.ROOT, "Weighted precision: %.4f%%%n", metrics.weightedPrecision * 100.0));
            writer.write(String.format(Locale.ROOT, "Weighted recall: %.4f%%%n", metrics.weightedRecall * 100.0));
            writer.write(String.format(Locale.ROOT, "Weighted F1: %.4f%%%n", metrics.weightedF1 * 100.0));
            writer.write("\nPer-fold rows and class counts:\n");
            writer.write("fold,rows,class0,class1,accuracy_percent\n");
            for (FoldResult fold : folds) {
                writer.write(String.format(
                        Locale.ROOT,
                        "%d,%d,%d,%d,%.4f%n",
                        fold.fold,
                        fold.rows,
                        fold.confusion[0][0] + fold.confusion[0][1],
                        fold.confusion[1][0] + fold.confusion[1][1],
                        fold.accuracy() * 100.0));
            }
            writer.write("\nLimitations: the interaction table does not store user or session identifiers, so true user/session-grouped validation cannot be performed. Exact feature-vector duplicates are grouped to prevent identical rows crossing folds. Potential dependence among non-identical interactions remains untestable.\n");
            writer.write("This is an offline evaluation of the current database snapshot; it does not change application code or database records.\n");
        }
    }

    private static void drawPerformance(Path path, Metrics metrics) throws IOException {
        int width = 1100;
        int height = 650;
        BufferedImage image = new BufferedImage(width, height, BufferedImage.TYPE_INT_RGB);
        Graphics2D graphics = image.createGraphics();
        graphics.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
        graphics.setColor(Color.WHITE);
        graphics.fillRect(0, 0, width, height);
        graphics.setColor(new Color(31, 78, 121));
        graphics.setFont(new Font("SansSerif", Font.BOLD, 24));
        graphics.drawString("TripTune Random Forest: 10-Fold CV Metrics", 55, 45);

        int left = 95;
        int top = 100;
        int chartHeight = 430;
        int chartWidth = 940;
        graphics.setFont(new Font("SansSerif", Font.PLAIN, 15));
        for (int tick = 0; tick <= 100; tick += 20) {
            int y = top + chartHeight - (chartHeight * tick / 100);
            graphics.setColor(new Color(220, 226, 232));
            graphics.drawLine(left, y, left + chartWidth, y);
            graphics.setColor(Color.DARK_GRAY);
            graphics.drawString(tick + "%", 48, y + 5);
        }

        String[] labels = {"Accuracy", "Pos. Precision", "Pos. Recall", "Pos. F1",
                "Weighted P", "Weighted R", "Weighted F1"};
        double[] values = {metrics.accuracy, metrics.positivePrecision, metrics.positiveRecall,
                metrics.positiveF1, metrics.weightedPrecision, metrics.weightedRecall, metrics.weightedF1};
        int slot = chartWidth / labels.length;
        for (int i = 0; i < values.length; i++) {
            int barWidth = 68;
            int barHeight = (int) Math.round(chartHeight * values[i]);
            int x = left + i * slot + (slot - barWidth) / 2;
            int y = top + chartHeight - barHeight;
            graphics.setColor(i == 0 ? new Color(31, 119, 180)
                    : i < 4 ? new Color(52, 152, 219) : new Color(46, 160, 125));
            graphics.fillRoundRect(x, y, barWidth, barHeight, 8, 8);
            graphics.setColor(Color.DARK_GRAY);
            graphics.setFont(new Font("SansSerif", Font.BOLD, 14));
            graphics.drawString(String.format(Locale.ROOT, "%.1f%%", values[i] * 100.0), x - 5, y - 10);
            graphics.setFont(new Font("SansSerif", Font.PLAIN, 13));
            graphics.drawString(labels[i], left + i * slot + 3, top + chartHeight + 28);
        }
        graphics.setColor(new Color(95, 105, 115));
        graphics.setFont(new Font("SansSerif", Font.PLAIN, 13));
        graphics.drawString("Positive class: selected (1). Weighted metrics use class support.", 55, 600);
        graphics.dispose();
        ImageIO.write(image, "png", path.toFile());
    }

    private static void drawConfusionMatrix(Path path, long[][] confusion) throws IOException {
        int width = 760;
        int height = 560;
        BufferedImage image = new BufferedImage(width, height, BufferedImage.TYPE_INT_RGB);
        Graphics2D graphics = image.createGraphics();
        graphics.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
        graphics.setColor(Color.WHITE);
        graphics.fillRect(0, 0, width, height);
        graphics.setColor(new Color(31, 78, 121));
        graphics.setFont(new Font("SansSerif", Font.BOLD, 24));
        graphics.drawString("Confusion Matrix (10-Fold CV)", 55, 50);
        graphics.setFont(new Font("SansSerif", Font.BOLD, 17));
        graphics.setColor(Color.DARK_GRAY);
        graphics.drawString("Predicted class", 315, 105);
        graphics.drawString("Actual class", 70, 180);
        graphics.drawString("0: ignored", 330, 145);
        graphics.drawString("1: selected", 495, 145);

        long max = Math.max(1, Math.max(Math.max(confusion[0][0], confusion[0][1]),
                Math.max(confusion[1][0], confusion[1][1])));
        String[] actual = {"0: ignored", "1: selected"};
        for (int row = 0; row < 2; row++) {
            int y = 185 + row * 150;
            graphics.setColor(Color.DARK_GRAY);
            graphics.setFont(new Font("SansSerif", Font.BOLD, 15));
            graphics.drawString(actual[row], 80, y + 78);
            for (int column = 0; column < 2; column++) {
                int x = 285 + column * 170;
                float intensity = (float) confusion[row][column] / max;
                int blue = 245 - Math.round(115 * intensity);
                graphics.setColor(new Color(blue, Math.min(255, blue + 7), 255));
                graphics.fillRect(x, y, 150, 115);
                graphics.setColor(new Color(100, 125, 150));
                graphics.setStroke(new BasicStroke(2));
                graphics.drawRect(x, y, 150, 115);
                graphics.setColor(new Color(20, 45, 70));
                graphics.setFont(new Font("SansSerif", Font.BOLD, 32));
                String value = Long.toString(confusion[row][column]);
                int textWidth = graphics.getFontMetrics().stringWidth(value);
                graphics.drawString(value, x + (150 - textWidth) / 2, y + 69);
            }
        }
        graphics.setColor(new Color(95, 105, 115));
        graphics.setFont(new Font("SansSerif", Font.PLAIN, 13));
        graphics.drawString("Rows are actual labels; columns are model predictions.", 55, 520);
        graphics.dispose();
        ImageIO.write(image, "png", path.toFile());
    }

    private static double divide(long numerator, long denominator) {
        return denominator == 0 ? 0.0 : (double) numerator / denominator;
    }

    private static final class Example {
        private final double[] features;
        private final int label;
        private Group group;

        private Example(double[] features, int label) {
            this.features = features;
            this.label = label;
        }
    }

    private static final class Group {
        private final int label;
        private final List<Example> examples = new ArrayList<>();
        private int fold = -1;

        private Group(int label) {
            this.label = label;
        }
    }

    private record FeatureKey(List<Long> bits) {}

    private static final class FoldResult {
        private final int fold;
        private final int rows;
        private final long[][] confusion;

        private FoldResult(int fold, int rows, long[][] confusion) {
            this.fold = fold;
            this.rows = rows;
            this.confusion = confusion;
        }

        private double accuracy() {
            long correct = confusion[0][0] + confusion[1][1];
            long total = correct + confusion[0][1] + confusion[1][0];
            return total == 0 ? 0.0 : (double) correct / total;
        }
    }

    private static final class Metrics {
        private final long tn;
        private final long fp;
        private final long fn;
        private final long tp;
        private final double accuracy;
        private final double positivePrecision;
        private final double positiveRecall;
        private final double positiveF1;
        private final double weightedPrecision;
        private final double weightedRecall;
        private final double weightedF1;

        private Metrics(long[][] confusion) {
            tn = confusion[0][0];
            fp = confusion[0][1];
            fn = confusion[1][0];
            tp = confusion[1][1];
            long total = tn + fp + fn + tp;
            long negativeSupport = tn + fp;
            long positiveSupport = fn + tp;
            accuracy = divide(tn + tp, total);
            positivePrecision = divide(tp, tp + fp);
            positiveRecall = divide(tp, tp + fn);
            positiveF1 = harmonic(positivePrecision, positiveRecall);

            double negativePrecision = divide(tn, tn + fn);
            double negativeRecall = divide(tn, tn + fp);
            double negativeF1 = harmonic(negativePrecision, negativeRecall);
            weightedPrecision = total == 0 ? 0.0
                    : (negativeSupport * negativePrecision + positiveSupport * positivePrecision) / total;
            weightedRecall = total == 0 ? 0.0
                    : (negativeSupport * negativeRecall + positiveSupport * positiveRecall) / total;
            weightedF1 = total == 0 ? 0.0
                    : (negativeSupport * negativeF1 + positiveSupport * positiveF1) / total;
        }

        private static Metrics from(long[][] confusion) {
            return new Metrics(confusion);
        }

        private static double harmonic(double left, double right) {
            return left + right == 0.0 ? 0.0 : 2.0 * left * right / (left + right);
        }
    }
}
