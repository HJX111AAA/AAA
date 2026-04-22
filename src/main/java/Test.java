import org.datavec.image.loader.NativeImageLoader;
import org.deeplearning4j.nn.conf.MultiLayerConfiguration;
import org.deeplearning4j.nn.conf.NeuralNetConfiguration;
import org.deeplearning4j.nn.conf.WorkspaceMode;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.dataset.DataSet;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;
import org.nd4j.linalg.ops.transforms.Transforms;
import org.nd4j.onnxruntime.runner.OnnxRuntimeRunner;

import javax.swing.*;
import javax.swing.text.BadLocationException;
import javax.swing.text.SimpleAttributeSet;
import javax.swing.text.StyleConstants;
import javax.swing.text.StyledDocument;
import java.awt.*;
import java.awt.event.ActionEvent;
import java.io.File;
import java.util.Arrays;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.Map;

public class Test {
    static void test1() throws Exception {
        convNeuronNetwork network = new convNeuronNetwork();
        // network.load_model("E:\\ShortestWay\\src\\main\\NetworkData");

        // 手动加载所有数据
        DataSet allData = convNeuronNetwork.load_data_manual("E:\\JAVAPictureData", 168, 224);
        System.out.println("总样本数: " + allData.numExamples());
        INDArray allFeatures = allData.getFeatures();
        INDArray allLabels = allData.getLabels();
        int totalSamples = allData.numExamples();
        int batchSize = 6;  // 一次最多训练6张图片

        int epochs = 50;
        for (int epoch = 0; epoch < epochs; epoch++) {
            double epochLoss = 0.0;
            int batchCount = 0;

            for (int i = 0; i < totalSamples; i += batchSize) {
                int end = Math.min(i + batchSize, totalSamples);
                INDArray batchFeatures = allFeatures.get(NDArrayIndex.interval(i, end));
                INDArray batchLabels = allLabels.get(NDArrayIndex.interval(i, end));

                network.fit(batchFeatures, batchLabels);

                // 计算当前批次的损失
                INDArray pred = network.forward_propagation(batchFeatures);
                double loss = network.cross_entropy_loss(pred, batchLabels);
                epochLoss += loss;
                batchCount++;
            }

            double avgLoss = epochLoss / batchCount;
            System.out.printf("Epoch %d, Average Loss: %.6f\n", epoch, avgLoss);
        }

        // 保存模型
//        network.save_model("E:\\ShortestWay\\src\\main\\NetworkData");
//        System.out.println("模型已保存");
    }

    static void test2() throws Exception {
        convNeuronNetwork network = new convNeuronNetwork();
        network.load_model("E:\\ShortestWay\\src\\main\\NetworkData");

        String[] imagePath = {"E:\\JAVAPictureData\\微信图片_20260412193221_225_19.jpg",
                "E:\\JAVAPictureData\\微信图片_20260412193222_226_19.jpg"
                ,"E:\\JAVAPictureData\\微信图片_20260412193223_227_19.jpg"
                ,"E:\\JAVAPictureData\\微信图片_20260412193223_228_19.jpg"
                ,"E:\\JAVAPictureData\\微信图片_20260412193224_229_19.jpg"
        };

        for(var ip : imagePath){
            INDArray input = convNeuronNetwork.load_data(ip, 168, 224);

            // 4. 前向传播得到预测概率
            INDArray output = network.forward_propagation(input);

            // 5. 获取预测类别（索引）
            int predictedClass = Nd4j.argMax(output, 1).getInt(0);

            // 6. 输出结果
            System.out.println("预测概率分布: " + output);
            System.out.println("预测类别索引: " + predictedClass);

            // 7. 如果你想显示类别名称（假设文件夹名就是标签）
            String[] classNames = {"lab", "struct","site1","dinnerhood"};  // 根据你的文件夹顺序
            System.out.println("预测类别: " + classNames[predictedClass]);
        }
    }
    /**
     * 测试 ONNX Runtime 推理
     * 使用 nd4j-onnxruntime 直接运行导出的 ONNX 模型
     */
    public static void test3() {
        try {
            String onnxPath = "F:\\PYthonTest\\ShortestWay\\CNNmodel.onnx";
            String imagePath = "E:\\JAVA项目测试数据\\0_lab\\微信图片_20260413191412_240_19.jpg";

            System.out.println("正在加载 ONNX 模型: " + onnxPath);
            File modelFile = new File(onnxPath);
            if (!modelFile.exists()) {
                System.err.println("ONNX 模型文件不存在: " + onnxPath);
                return;
            }

            // 1. 构建Runner
            OnnxRuntimeRunner runner = OnnxRuntimeRunner.builder()
                    .modelUri(modelFile.getAbsolutePath())
                    .build();
            System.out.println("ONNX Runtime Runner 构建成功 ✓");

            // 2. 加载并预处理图片
            int height = 168;
            int width = 224;
            NativeImageLoader loader = new NativeImageLoader(height, width, 3);
            INDArray input = loader.asMatrix(new File(imagePath));
            input.divi(255.0);
            INDArray mean = Nd4j.create(new double[]{0.485, 0.456, 0.406}).reshape(1, 3, 1, 1);
            INDArray std = Nd4j.create(new double[]{0.229, 0.224, 0.225}).reshape(1, 3, 1, 1);
            input.subi(mean).divi(std);

            // 3. 检查数据形状和排序（关键！）
            System.out.println("原始数据形状: " + Arrays.toString(input.shape()));
            INDArray inputC = input.dup('c'); // 转换为 c order

            // 4. 准备输入（请务必核对 'input' 这个名称是否正确）
            Map<String, INDArray> inputs = new LinkedHashMap<>();
            inputs.put("input", inputC);

            // 5. 执行推理
            Map<String, INDArray> outputs = runner.exec(inputs);
            INDArray output = outputs.get("output");
            INDArray probabilities = Transforms.softmax(output,true);  // 沿行应用 softmax
            int predictedClass = Nd4j.argMax(probabilities, 1).getInt(0);
            double confidence = probabilities.getDouble(predictedClass);


            System.out.println("预测类别索引: " + predictedClass);
            System.out.println("置信度: " + String.format("%.4f", confidence));
            System.out.println("完整概率分布: " + probabilities);

        } catch (Exception e) {
            System.err.println("ONNX Runtime 推理测试失败:");
            e.printStackTrace();
        }
    }

    public static void test4() {
        System.out.println(CONST_NUM.PATH_ONNX_SAVE);
    }

    public static void test5() {
        // 使用 SwingUtilities 确保界面线程安全
        SwingUtilities.invokeLater(() -> {
            JFrame frame = new JFrame("图片插入示例 - JTextPane");
            frame.setDefaultCloseOperation(JFrame.EXIT_ON_CLOSE);
            frame.setSize(600, 500);
            frame.setLocationRelativeTo(null); // 居中显示

            // 1. 创建 JTextPane 并获取 StyledDocument
            JTextPane textPane = new JTextPane();
            StyledDocument doc = textPane.getStyledDocument();

            // 2. 将 JTextPane 放入滚动面板
            JScrollPane scrollPane = new JScrollPane(textPane);
            scrollPane.setVerticalScrollBarPolicy(JScrollPane.VERTICAL_SCROLLBAR_ALWAYS);

            // 3. 创建“插入图片”按钮
            JButton insertButton = new JButton("插入图片");
            insertButton.addActionListener((ActionEvent e) -> {
                // 弹出文件选择器
                JFileChooser fileChooser = new JFileChooser();
                fileChooser.setDialogTitle("选择一张图片");
                // 可选：限制文件类型（仅显示常见图片格式）
                fileChooser.setFileFilter(new javax.swing.filechooser.FileNameExtensionFilter(
                        "图片文件 (jpg, png, gif, bmp)", "jpg", "jpeg", "png", "gif", "bmp"));

                int result = fileChooser.showOpenDialog(frame);
                if (result == JFileChooser.APPROVE_OPTION) {
                    File selectedFile = fileChooser.getSelectedFile();
                    // 加载图片并缩放
                    ImageIcon originalIcon = new ImageIcon(selectedFile.getAbsolutePath());
                    // 缩放图片，宽度和高度设为 150 像素（可根据需要修改）
                    Image scaledImage = originalIcon.getImage().getScaledInstance(168, 224, Image.SCALE_SMOOTH);
                    ImageIcon scaledIcon = new ImageIcon(scaledImage);

                    // 准备图片属性集（将图片作为图标嵌入）
                    SimpleAttributeSet imageAttr = new SimpleAttributeSet();
                    StyleConstants.setIcon(imageAttr, scaledIcon);

                    // 确定插入位置：获取当前光标位置，如果没有光标则插入到末尾
                    int caretPosition = textPane.getCaretPosition();
                    if (caretPosition < 0 || caretPosition > doc.getLength()) {
                        caretPosition = doc.getLength();
                    }

                    try {
                        // 插入图片（注意：StyledDocument 中插入图标需要配合一个字符，这里插入一个空格作为图片的载体）
                        doc.insertString(caretPosition, " ", imageAttr);
                        // 可选：图片后面自动换行，方便继续输入文字
                        doc.insertString(caretPosition + 1, "\n", null);
                    } catch (BadLocationException ex) {
                        ex.printStackTrace();
                        JOptionPane.showMessageDialog(frame, "插入图片失败：" + ex.getMessage(),
                                "错误", JOptionPane.ERROR_MESSAGE);
                    }
                }
            });

            // 4. 将按钮和滚动面板添加到 frame
            JPanel buttonPanel = new JPanel(new FlowLayout(FlowLayout.LEFT));
            buttonPanel.add(insertButton);
            frame.add(buttonPanel, BorderLayout.NORTH);
            frame.add(scrollPane, BorderLayout.CENTER);

            // 启动时在文档中插入一些提示文字
            try {
                doc.insertString(0, "点击上方按钮，选择图片即可插入到光标当前位置。\n\n", null);
            } catch (BadLocationException ex) {
                ex.printStackTrace();
            }

            frame.setVisible(true);
        });
    }

    public static void main(String[] args) {
        test5();
    }
}
