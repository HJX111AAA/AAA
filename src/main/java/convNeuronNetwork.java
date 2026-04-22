import org.datavec.api.split.FileSplit;
import org.datavec.image.loader.NativeImageLoader;
import org.datavec.image.recordreader.ImageRecordReader;
import org.deeplearning4j.datasets.datavec.RecordReaderDataSetIterator;
import org.deeplearning4j.nn.api.OptimizationAlgorithm;
import org.deeplearning4j.nn.conf.*;
import org.deeplearning4j.nn.conf.inputs.InputType;
import org.deeplearning4j.nn.conf.layers.*;
import org.deeplearning4j.nn.multilayer.MultiLayerNetwork;
import org.deeplearning4j.nn.weights.WeightInit;
import org.deeplearning4j.optimize.listeners.ScoreIterationListener;
import org.nd4j.linalg.activations.Activation;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.dataset.DataSet;
import org.nd4j.linalg.dataset.api.iterator.DataSetIterator;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.learning.config.Adam;
import org.nd4j.linalg.lossfunctions.LossFunctions;
import org.nd4j.linalg.ops.transforms.Transforms;
import org.nd4j.onnxruntime.runner.OnnxRuntimeRunner;

import java.io.File;
import java.io.IOException;
import java.util.*;

public class convNeuronNetwork {
    private MultiLayerNetwork model;
    private int class_num = 4;
    private double learningRate = 0.001;

    // 构造函数：构建网络（输入固定 168x224）
    public convNeuronNetwork() {

        int height = 168;
        int width = 224;
        int channels = 3;

        // 构建网络配置
        MultiLayerConfiguration conf = new NeuralNetConfiguration.Builder()
                .seed(123)
                .optimizationAlgo(OptimizationAlgorithm.STOCHASTIC_GRADIENT_DESCENT)
                .updater(new Adam(learningRate))
                .weightInit(WeightInit.XAVIER)
                .list()
                // 卷积层1 + 池化
                .layer(0, new ConvolutionLayer.Builder(3, 3)
                        .nIn(channels)
                        .nOut(32)
                        .stride(1, 1)
                        .padding(1, 1)
                        .activation(Activation.RELU)
                        .build())
                .layer(1, new SubsamplingLayer.Builder(PoolingType.MAX)
                        .kernelSize(2, 2)
                        .stride(2, 2)
                        .build())
                // 卷积层2 + 池化
                .layer(2, new ConvolutionLayer.Builder(3, 3)
                        .nOut(64)
                        .stride(1, 1)
                        .padding(1, 1)
                        .activation(Activation.RELU)
                        .build())
                .layer(3, new SubsamplingLayer.Builder(PoolingType.MAX)
                        .kernelSize(2, 2)
                        .stride(2, 2)
                        .build())
                // 卷积层3 + 池化
                .layer(4, new ConvolutionLayer.Builder(3, 3)
                        .nOut(128)
                        .stride(1, 1)
                        .padding(1, 1)
                        .activation(Activation.RELU)
                        .build())
                .layer(5, new SubsamplingLayer.Builder(PoolingType.MAX)
                        .kernelSize(2, 2)
                        .stride(2, 2)
                        .build())
                // 卷积层4 + 池化
                .layer(6, new ConvolutionLayer.Builder(3, 3)
                        .nOut(256)
                        .stride(1, 1)
                        .padding(1, 1)
                        .activation(Activation.RELU)
                        .build())
                .layer(7, new SubsamplingLayer.Builder(PoolingType.MAX)
                        .kernelSize(2, 2)
                        .stride(2, 2)
                        .build())
                // 展平层
                .layer(8, new DenseLayer.Builder()
                        .nOut(128)
                        .activation(Activation.RELU)
                        .dropOut(0.5)
                        .build())
                // 输出层 Softmax
                .layer(9, new OutputLayer.Builder(LossFunctions.LossFunction.NEGATIVELOGLIKELIHOOD)
                        .nOut(class_num)
                        .activation(Activation.SOFTMAX)
                        .build())
                .setInputType(InputType.convolutional(height, width, channels))
                .build();

        model = new MultiLayerNetwork(conf);
        model.init();
    }

    // 前向传播（返回概率分布）
    public INDArray forward_propagation(INDArray X) {
        return model.output(X);
    }

    // 训练一个批次（数据已经做好，直接调用 DL4J 的 fit）
    public void fit(INDArray X, INDArray Y) {
        DataSet dataSet = new DataSet(X, Y);
        model.fit(dataSet);
    }

    // 训练 DataSetIterator（批量训练）
    public void fit(DataSetIterator iterator) {
        model.fit(iterator);
    }

    // 损失函数
    double cross_entropy_loss(INDArray predictions, INDArray labels) {
        INDArray clipped = Transforms.max(predictions, 1e-7);
        INDArray log_probs = Transforms.log(clipped);
        INDArray loss_per_example = log_probs.mul(labels).sum(1).neg();
        return loss_per_example.meanNumber().doubleValue();
    }

    // 保存模型
    public void save_model(String folderPath) throws IOException {
        File folder = new File(folderPath);
        if (!folder.exists()) folder.mkdirs();
        org.deeplearning4j.util.ModelSerializer.writeModel(model, new File(folder, "model.zip"), true);
        System.out.println("模型已保存到: " + folderPath);
    }

    // 加载模型
    public void load_model(String folderPath) throws IOException {
        File modelFile = new File(folderPath, "model.zip");
        if (!modelFile.exists()) throw new IOException("模型文件不存在: " + modelFile);
        model = org.deeplearning4j.util.ModelSerializer.restoreMultiLayerNetwork(modelFile);
        System.out.println("模型已从 " + folderPath + " 加载完成");
    }

    // 静态方法：加载单张图片为 INDArray（已缩放和归一化）
    static INDArray load_data(String imagePath, int targetHeight, int targetWidth) throws IOException {
        File imgFile = new File(imagePath);
        if (!imgFile.exists()) {
            throw new IOException("图片文件不存在: " + imagePath);
        }

        // 使用 NativeImageLoader 加载图片
        NativeImageLoader loader = new NativeImageLoader(targetHeight, targetWidth, 3);
        INDArray image = loader.asMatrix(imgFile);

        // 归一化：像素值从 0~255 映射到 0~1
        image.divi(255.0);

        return image;  // 形状: [1, 3, targetHeight, targetWidth]
    }

    public static DataSet load_data_manual(String dataDir, int targetHeight, int targetWidth) throws IOException {
        File dirFile = new File(dataDir);
        if (!dirFile.exists() || !dirFile.isDirectory()) {
            throw new IOException("数据目录不存在: " + dataDir);
        }

        // 获取所有子文件夹（每个子文件夹代表一个类别）
        File[] subDirs = dirFile.listFiles(File::isDirectory);
        if (subDirs == null || subDirs.length == 0) {
            throw new IOException("没有找到子文件夹（类别）");
        }
        Arrays.sort(subDirs);  // 保证标签顺序一致
        int numClasses = subDirs.length;

        List<INDArray> featureList = new ArrayList<>();
        List<INDArray> labelList = new ArrayList<>();

        for (int labelIdx = 0; labelIdx < subDirs.length; labelIdx++) {
            File subDir = subDirs[labelIdx];
            File[] files = subDir.listFiles();
            if (files == null) continue;

            for (File file : files) {
                if (file.isDirectory()) continue;
                try {
                    // 加载图片（无论是否有扩展名）
                    NativeImageLoader loader = new NativeImageLoader(targetHeight, targetWidth, 3);
                    INDArray image = loader.asMatrix(file);
                    image.divi(255.0);  // 归一化到 [0,1]
                    featureList.add(image);

                    // 创建 one-hot 标签
                    INDArray label = Nd4j.zeros(1, numClasses);
                    label.putScalar(0, labelIdx, 1.0);
                    labelList.add(label);
                } catch (Exception e) {
                    System.err.println("跳过无法加载的文件: " + file.getAbsolutePath() + " - " + e.getMessage());
                }
            }
        }

        if (featureList.isEmpty()) {
            throw new IOException("没有找到任何可加载的图片");
        }

        // 合并所有样本为一个 DataSet
        INDArray features = Nd4j.vstack(featureList);
        INDArray labels = Nd4j.vstack(labelList);
        return new DataSet(features, labels);
    }

    // 返回识别的类型 0~100
    static int predict(OnnxRuntimeRunner runner,String imagePath) {
        try {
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
            INDArray inputC = input.dup('c'); // 转换为 c order

            // 4. 准备输入（请务必核对 'input' 这个名称是否正确）
            Map<String, INDArray> inputs = new LinkedHashMap<>();
            inputs.put("input", inputC);  //onnx 接口

            // 5. 执行推理
            Map<String, INDArray> outputs = runner.exec(inputs);
            INDArray output = outputs.get("output");  //onnx接口
            INDArray probabilities = Transforms.softmax(output,true);  // 沿行应用 softmax
            int predictedClass = Nd4j.argMax(probabilities, 1).getInt(0);
            double confidence = probabilities.getDouble(predictedClass);
//            System.out.println("预测类别索引: " + predictedClass);
//            System.out.println("置信度: \n" + String.format("%.4f", confidence));
//            System.out.println("完整概率分布: " + probabilities);

            return predictedClass;
        } catch (Exception e) {
            System.err.println("ONNX Runtime 推理测试失败:");
            e.printStackTrace();
        }
        return -1;
    }

}