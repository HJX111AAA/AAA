import org.bytedeco.javacv.FrameFilter;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.onnxruntime.runner.OnnxRuntimeRunner;

import javax.swing.*;
import javax.swing.filechooser.FileNameExtensionFilter;
import java.awt.*;
import java.awt.event.ActionEvent;
import java.awt.event.ActionListener;
import java.awt.event.MouseAdapter;
import java.awt.event.MouseEvent;
import java.awt.image.BufferedImage;
import javax.imageio.ImageIO;
import java.io.File;
import java.io.IOException;
import java.util.ArrayList;

import static javax.print.attribute.standard.MediaSizeName.A;

public class GUI extends JFrame {

    private JLabel imagePreviewLabel;  // 显示图片的标签
    public JTextArea infoArea;        // 显示图片信息
    public String test_end = ""; // 绝对路径
    private String test_start = "";  // 模拟起点
    private int site_start = 1;
    private SPFA spfa = new SPFA();
    private static int sitenum=0;
    public String getWait_to_predict() {
        return test_end;
    }
    public void setWait_to_predict(String wait_to_predict) {
        this.test_end = wait_to_predict;
    }

    // 内置识别按钮
    public GUI(OnnxRuntimeRunner runner) {
        setTitle("路线规划");
        setDefaultCloseOperation(JFrame.EXIT_ON_CLOSE);
        setSize(700, 500);
        setLocationRelativeTo(null);

        // 主面板
        JPanel mainPanel = new JPanel(new BorderLayout(10, 10));

        /**
         * 左侧：历史记录
         * last：跳转到上一次的记录
         *
         */


        /**
         *右侧：左边起点，右边终点，居中
         * 左右都有识别，上传按钮
         * 可选：输入，拍照，手写（待实现）
         * 路线显示在新的弹窗中(待连线)
         */
         JPanel leftPanel = new JPanel(new GridLayout(1, 1));
         JPanel rightPanel = new JPanel(new GridLayout(1, 1));

         JButton startbt = new JButton("start");
         JButton endbt = new JButton("end");

        JTextField start = new JTextField();
        JTextField end = new JTextField();

        startbt.addActionListener(new ActionListener() {
            @Override
            public void actionPerformed(ActionEvent e) {}
        });
        endbt.addActionListener(new MyAction(){
            @Override
            public void actionPerformed(ActionEvent e) {

            }
        });


         start.addActionListener(e -> {

         });


    }

    // 传图
    private void uploadImage() {
        // 1. 创建文件选择器
        JFileChooser fileChooser = new JFileChooser();
        fileChooser.setDialogTitle("选择图片文件");

        // 2. 设置文件过滤器（只显示图片格式）
        FileNameExtensionFilter filter = new FileNameExtensionFilter(
                "图片文件 (*.jpg, *.jpeg, *.png, *.gif, *.bmp)",
                "jpg", "jpeg", "png", "gif", "bmp"
        );
        fileChooser.setFileFilter(filter);

        // 3. 设置默认目录（用户图片文件夹）
        File picturesDir = new File(CONST_NUM.PATH_TRAIN);
        if (picturesDir.exists()) {
            fileChooser.setCurrentDirectory(picturesDir);
        }

        // 4. 显示对话框并获取用户选择
        int result = fileChooser.showOpenDialog(this);

        // 5. 如果用户点击了"打开"
        if (result == JFileChooser.APPROVE_OPTION) {
            if(!test_end.equals("")){
                JOptionPane.showMessageDialog(null, "你有个图片等着识别");
            }
            else {
                // 得到Flie信息
                File selectedFile = fileChooser.getSelectedFile();

                // 6. 显示图片
                displayImage(selectedFile);

                //得到绝对路径
                test_end = selectedFile.getAbsolutePath().toString();

                // 7. 显示图片信息
                displayImageInfo(selectedFile);
            }
        }
    }

    // 预览图片
    private void displayImage(File imageFile) {
        try {
            // 读取原始图片
            BufferedImage originalImage = ImageIO.read(imageFile);

            if (originalImage == null) {
                imagePreviewLabel.setText("无法读取图片文件\n\n请确保文件是有效的图片格式");
                imagePreviewLabel.setIcon(null);
                return;
            }

            // 获取标签的可用大小（考虑边框和内边距）
            int maxWidth = imagePreviewLabel.getWidth() - 20;
            int maxHeight = imagePreviewLabel.getHeight() - 20;

            // 如果标签还没显示，使用默认大小
            if (maxWidth <= 0) maxWidth = 300;
            if (maxHeight <= 0) maxHeight = 300;

            // 计算缩放比例
            int originalWidth = originalImage.getWidth();
            int originalHeight = originalImage.getHeight();

            double widthRatio = (double) maxWidth / originalWidth;
            double heightRatio = (double) maxHeight / originalHeight;
            double ratio = Math.min(widthRatio, heightRatio);

            int scaledWidth = (int) (originalWidth * ratio);
            int scaledHeight = (int) (originalHeight * ratio);

            // 缩放图片
            Image scaledImage = originalImage.getScaledInstance(
                    scaledWidth, scaledHeight, Image.SCALE_SMOOTH
            );

            // 设置到标签
            imagePreviewLabel.setIcon(new ImageIcon(scaledImage));
            imagePreviewLabel.setText("");  // 清空文字

        } catch (IOException e) {
            imagePreviewLabel.setText("加载图片失败\n\n" + e.getMessage());
            imagePreviewLabel.setIcon(null);
        }
    }

    // 展示图片信息
    private void displayImageInfo(File imageFile) {
        StringBuilder info = new StringBuilder();
        info.append(" 文件名: ").append(imageFile.getName()).append("\n");
        info.append(" 路径: ").append(imageFile.getAbsolutePath()).append("\n");
        info.append(" 大小: ").append(String.format("%.2f", imageFile.length() / 1024.0)).append(" KB\n");
        info.append(" 修改时间: ").append(new java.util.Date(imageFile.lastModified())).append("\n");
        // 尝试获取图片尺寸
        try {
            BufferedImage img = ImageIO.read(imageFile);
            if (img != null) {
                info.append("📐 尺寸: ").append(img.getWidth()).append(" x ").append(img.getHeight()).append(" 像素\n");
            }
        } catch (IOException e) {
            info.append("⚠️ 无法读取图片尺寸\n");
        }


        infoArea.setText(info.toString());
    }

    // 用的时候记得删
    public static void main(String[] args) {
        File modelFile = new File(CONST_NUM.PATH_ONNX_SAVE);
        OnnxRuntimeRunner runner = OnnxRuntimeRunner.builder()
                .modelUri(modelFile.getAbsolutePath())
                .build();

        SwingUtilities.invokeLater(() -> {
            new GUI(runner).setVisible(true);
        });
    }

    // 弹出新框
    private void jumpnewframe(int location){
        JFrame shortway = new JFrame("new frame");
        shortway.setDefaultCloseOperation(JFrame.DISPOSE_ON_CLOSE);
        shortway.setResizable(true);
        shortway.setVisible(true);
        shortway.setSize(800,800);
        shortway.setLocationRelativeTo(null);

        // 显示路线
        BackgroundPanel bpl = new BackgroundPanel("C:\\Users\\25512\\Pictures\\JAVA项目\\屏幕截图 2026-04-21 102657.png", 600, 470);

        //文字显示板
        JTextArea textArea = new JTextArea();
        textArea.setEditable(false);

        // 获取坐标
        bpl.addMouseListener(new MouseAdapter(){
            @Override
            public void mouseClicked(MouseEvent e){
                int x = e.getX();
                int y = e.getY();
                System.out.println(++sitenum + " " + x + " " + y);
            }
        });

        // 组装
        shortway.add(bpl, BorderLayout.CENTER);
        shortway.add(textArea, BorderLayout.SOUTH);

        //显示信息
        String infomation = "";
        infomation+="识别到的位置是"+location+"\n";

        // 计算途径点并输出信息
        try{
            spfa.readData(CONST_NUM.PATH_MapData);
            spfa.spfaAlgo(site_start);
            double dist = spfa.dist(location);
            ArrayList<Integer> mid = spfa.passpoint(location);
            infomation+="路程为"+dist+"\n";
            infomation+="途径点为";
            for(int i=0;i<mid.size()-1;i++){
                infomation+=mid.get(i)+"->";
            }
            infomation+=mid.get(mid.size()-1);
            infomation+="\n";
        } catch(Exception e){e.printStackTrace();}
        textArea.setText(infomation);
    }

}

class MyAction implements ActionListener{
    @Override
    public void actionPerformed(ActionEvent e) {

    }
}

class BackgroundPanel extends JPanel {
    private Image bgImage;

    public BackgroundPanel(String imagePath, int width, int height) {
        try {
            ImageIcon icon = new ImageIcon(imagePath);
            // 缩放图片到指定大小（500x700）
            bgImage = icon.getImage().getScaledInstance(width, height, Image.SCALE_SMOOTH);
        } catch (Exception e) {
            e.printStackTrace();
        }
        setLayout(new BorderLayout()); // 保持原有布局
    }

    @Override
    protected void paintComponent(Graphics g) {
        super.paintComponent(g);
        if (bgImage != null) {
            g.drawImage(bgImage, 0, 0, getWidth(), getHeight(), this);
        }
    }
}