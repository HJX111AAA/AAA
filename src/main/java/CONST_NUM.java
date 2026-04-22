public class CONST_NUM {
    static String Path = System.getProperty("user.dir");
    //训练数据集
    static String PATH_TRAIN =  "F:\\PYthonTest\\ShortestWay\\JAVAPicture";
    //测试数据集
    static String PATH_CHECK = Path + "\\src\\JAVA项目测试数据";
    // pth模型保存地址
    static String PATH_MODEL_SAVE = Path + "\\src\\CNNmodelData.pth";
    // onnx模型保存地址
    static String PATH_ONNX_SAVE = "F:\\PYthonTest\\ShortestWay\\CNNmodel.onnx";
    //分类数
    static final int NUM_CLASS = 14;
    // 统一图片宽度
    static final int WIDTH = 168;
    // 统一图片宽度
    static final int HEIGHT = 224;

    static final String PATH_MapData = "E:\\ShortestWay\\src\\main\\Map_Data";

}
