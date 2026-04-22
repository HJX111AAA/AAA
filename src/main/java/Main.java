import org.bytedeco.opencv.presets.opencv_core;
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
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.Map;

public class Main {
    public static void main(String[] args) throws Exception {
//        long startTime = System.currentTimeMillis();
        convNeuronNetwork network = new convNeuronNetwork();
        String onnxPath = CONST_NUM.PATH_ONNX_SAVE;
        String imagePath = "D:\\HONOR Share\\Honor Share\\IMG_20260419_125634.jpg";

        File modelFile = new File(onnxPath);

        // 1. 构建Runner
        OnnxRuntimeRunner runner = OnnxRuntimeRunner.builder()
                .modelUri(modelFile.getAbsolutePath())
                .build();

        ArrayList<String> test = new ArrayList<>();
        test.add("D:\\HONOR Share\\Honor Share\\IMG_20260419_125634.jpg");


//        for(int i=0;i<=10;i++){
            int ans = convNeuronNetwork.predict(runner, imagePath);
            System.out.println(ans);
//        }

    }
}