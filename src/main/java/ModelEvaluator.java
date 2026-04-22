import org.nd4j.onnxruntime.runner.OnnxRuntimeRunner;
import java.io.File;
import java.util.*;

/**
 * 模型评估调试类
 * 用于批量测试图片并计算准确率
 *
 * 使用方式：
 * ModelEvaluator.quickEvaluate(CONST_NUM.PATH_ONNX_SAVE, CONST_NUM.PATH_TRAIN);
 */
public class ModelEvaluator {

    private OnnxRuntimeRunner runner;
    private Map<String, Integer> labelToId;  // 标签名 -> ID 映射
    private Map<Integer, String> idToLabel;  // ID -> 标签名映射
    private String dataDir;

    /**
     * 构造函数
     * @param runner ONNX Runtime 运行器
     * @param dataDir 数据根目录（如 E:\JAVAPictureData）
     */
    public ModelEvaluator(OnnxRuntimeRunner runner, String dataDir) {
        this.runner = runner;
        this.dataDir = dataDir;
        buildLabelMapping();
    }

    /**
     * 从文件夹结构构建标签映射
     * 文件夹名按字母顺序排序，与训练时的 ImageFolder 保持一致
     */
    private void buildLabelMapping() {
        File dir = new File(dataDir);
        if (!dir.exists() || !dir.isDirectory()) {
            throw new IllegalArgumentException("数据目录不存在: " + dataDir);
        }

        File[] subDirs = dir.listFiles(File::isDirectory);
        if (subDirs == null || subDirs.length == 0) {
            throw new IllegalArgumentException("数据目录下没有子文件夹");
        }

        // 按字母顺序排序（与 ImageFolder 行为一致）
        Arrays.sort(subDirs);

        labelToId = new LinkedHashMap<>();
        idToLabel = new LinkedHashMap<>();

        for (int i = 0; i < subDirs.length; i++) {
            String labelName = subDirs[i].getName();
            labelToId.put(labelName, i);
            idToLabel.put(i, labelName);
        }

        System.out.println("=== 标签映射（按字母顺序）===");
        for (Map.Entry<String, Integer> entry : labelToId.entrySet()) {
            System.out.println(entry.getValue() + " -> " + entry.getKey());
        }
        System.out.println("================================");
    }

    /**
     * 评估整个数据集的准确率
     * @return 评估结果对象
     */
    public EvaluationResult evaluate() {
        EvaluationResult result = new EvaluationResult();

        for (Map.Entry<String, Integer> entry : labelToId.entrySet()) {
            String labelName = entry.getKey();
            int trueLabelId = entry.getValue();
            String folderPath = dataDir + File.separator + labelName;

            evaluateFolder(folderPath, trueLabelId, labelName, result);
        }

        result.printSummary();
        return result;
    }

    /**
     * 评估单个文件夹
     */
    private void evaluateFolder(String folderPath, int trueLabelId, String labelName, EvaluationResult result) {
        File folder = new File(folderPath);
        if (!folder.exists() || !folder.isDirectory()) {
            System.err.println("警告：文件夹不存在 " + folderPath);
            return;
        }

        File[] images = folder.listFiles((dir, name) -> {
            String lower = name.toLowerCase();
            return lower.endsWith(".jpg") || lower.endsWith(".jpeg") ||
                    lower.endsWith(".png") || lower.endsWith(".bmp") ||
                    lower.endsWith(".jfif");
        });

        if (images == null || images.length == 0) {
            System.out.println("文件夹 " + labelName + " 中没有图片");
            return;
        }

        int correct = 0;
        List<String> errors = new ArrayList<>();

        for (File img : images) {
            try {
                int predicted = convNeuronNetwork.predict(runner, img.getAbsolutePath());
                boolean isCorrect = (predicted == trueLabelId);
                if (isCorrect) {
                    correct++;
                } else {
                    String predictedLabel = idToLabel.getOrDefault(predicted, "未知(" + predicted + ")");
                    errors.add(String.format("  %s -> 预测为: %s (ID:%d)",
                            img.getName(), predictedLabel, predicted));
                }
            } catch (Exception e) {
                System.err.println("处理图片失败: " + img.getAbsolutePath());
                e.printStackTrace();
            }
        }

        int total = images.length;
        double accuracy = (double) correct / total * 100;

        result.addCategoryResult(labelName, total, correct, accuracy, errors);
    }

    /**
     * 评估结果内部类
     */
    public static class EvaluationResult {
        private List<CategoryResult> categoryResults = new ArrayList<>();
        private int totalImages = 0;
        private int totalCorrect = 0;

        private void addCategoryResult(String labelName, int total, int correct, double accuracy, List<String> errors) {
            categoryResults.add(new CategoryResult(labelName, total, correct, accuracy, errors));
            totalImages += total;
            totalCorrect += correct;
        }

        public void printSummary() {
            System.out.println("\n========== 评估结果汇总 ==========");
            System.out.printf("%-25s %8s %8s %10s%n", "类别", "总数", "正确", "准确率");
            System.out.println("------------------------------------------------");

            for (CategoryResult cr : categoryResults) {
                System.out.printf("%-25s %8d %8d %9.2f%%%n",
                        cr.labelName, cr.total, cr.correct, cr.accuracy);
                if (!cr.errors.isEmpty()) {
                    System.out.println("  错误列表:");
                    for (String err : cr.errors) {
                        System.out.println(err);
                    }
                }
            }

            double totalAccuracy = (double) totalCorrect / totalImages * 100;
            System.out.println("------------------------------------------------");
            System.out.printf("总计: %d 张图片, 正确: %d, 准确率: %.2f%%%n",
                    totalImages, totalCorrect, totalAccuracy);
            System.out.println("========================================");
        }

        public double getTotalAccuracy() {
            return (double) totalCorrect / totalImages * 100;
        }

        public int getTotalImages() {
            return totalImages;
        }

        public int getTotalCorrect() {
            return totalCorrect;
        }

        public List<CategoryResult> getCategoryResults() {
            return categoryResults;
        }
    }

    public static class CategoryResult {
        public final String labelName;
        public final int total;
        public final int correct;
        public final double accuracy;
        public final List<String> errors;

        public CategoryResult(String labelName, int total, int correct, double accuracy, List<String> errors) {
            this.labelName = labelName;
            this.total = total;
            this.correct = correct;
            this.accuracy = accuracy;
            this.errors = errors;
        }
    }

    /**
     * 快速评估入口（用于 main 方法测试）
     * @param onnxPath ONNX 模型路径
     * @param dataDir 数据根目录
     */
    public static void quickEvaluate(String onnxPath, String dataDir) {
        File modelFile = new File(onnxPath);
        if (!modelFile.exists()) {
            System.err.println("ONNX 模型不存在: " + onnxPath);
            return;
        }

        OnnxRuntimeRunner runner = OnnxRuntimeRunner.builder()
                .modelUri(modelFile.getAbsolutePath())
                .build();

        ModelEvaluator evaluator = new ModelEvaluator(runner, dataDir);
        evaluator.evaluate();
    }

    /**
     * 主方法 - 用于直接运行测试
     */
    public static void main(String[] args) {
        // 请根据实际情况修改路径
        String onnxPath = CONST_NUM.PATH_ONNX_SAVE;
        String dataDir = CONST_NUM.PATH_TRAIN;

        quickEvaluate(onnxPath, dataDir);
    }
}