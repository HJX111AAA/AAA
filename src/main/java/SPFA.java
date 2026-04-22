import java.io.BufferedReader;
import java.io.FileReader;
import java.util.*;

public class SPFA {
    ArrayList<Node> edges = new ArrayList<>();

    int Start, nodeSize;
    int mapCreated, spfaed;

    private int[] ReMap;
    private Map<Integer,Integer> map;

    private ArrayList<NodeInfo>[] G;
    private int [] previous;
    private double[] dist;

    // zan shi bu yong
    private void clearShortestWay(){
        if(spfaed == -1){
            spfaed = -1;
            for(int i = 0; i <= nodeSize; i++){
                dist[i] = -1.0;
                previous[i] = -1;
            }
        }
    }

    // 船部清空，保留边
    void clearAll(){
        mapCreated = spfaed = -1;
        Start = nodeSize = -1;

        previous = null;
        dist = null;

        G = null;

        ReMap = null;
        map = new HashMap<>();

    }

    // 构造hs
    SPFA(){
        clearAll();
    }

    // 返回中间点列表（包括start end）
    public ArrayList<Integer> passpoint(int end){
        ArrayList<Integer> list = new ArrayList<>();
        if(spfaed == -1) {
            System.out.println("未计算最短路， 不能计算路径");
            return null;
        }

        int u = map.get(end);
        int startP = map.get(Start);
        while(u != startP && u != -1){
            list.add(ReMap[u]);
            u = previous[u];
        }

        if(u == -1) {
            System.out.println(" 不能达到 " + end);
            return null;
        }

        list.add(ReMap[u]);
        Collections.reverse(list);
        return list;
    }

    // 返回距离
    public double dist(int end){
//        System.out.println(end);
        if(previous[map.get(end)] <= 0) {
            System.out.println(" 不能达到 " + end);
            return -1;
        }
        return dist[map.get(end)];
    }
    // 读图
    public void readData(String MapData) throws Exception {
        BufferedReader reader = null;
        try {
            reader = new BufferedReader(new FileReader(CONST_NUM.PATH_MapData));
            String line;
            boolean isFirstLine = true;

            while ((line = reader.readLine()) != null) {
                // 跳过空行
                if (line.trim().isEmpty()) continue;

                // 跳过第一行标题
                if (isFirstLine) {
                    isFirstLine = false;
                    continue;
                }

                // 按空格分割
                String[] parts = line.trim().split("\\s+");
                if (parts.length >= 3) {
                    int start = Integer.parseInt(parts[0]);
                    int end = Integer.parseInt(parts[1]);
                    double length = Double.parseDouble(parts[2]);

                    edges.add(new Node(start, end, length));
                }
            }
        } catch (Exception e) {
            e.printStackTrace();
        }
    }

    // 中间(建立映射)
    private void mapHashCreat()  {

        Set<Integer> set = new HashSet<>();
        for (Node edge : edges) {
            set.add(edge.u);
            set.add(edge.v);
        }
        int nodeCnt = set.size();

        nodeSize = nodeCnt;
        ReMap = new int[nodeSize + 1];
        int index = 0;
        for(Integer u : set) {
            index++;
            ReMap[u] = index;
            map.put(u, index);
        }
    }

    // 中间（建图）
    private void mapCreate(){
        mapHashCreat();
        G = new ArrayList[nodeSize + 1];
        for(int i = 0; i <= nodeSize; i++) G[i] = new ArrayList<>();
        for (Node edge : edges) {
            if(edge.w > 0){
                int u = map.get(edge.u);
                int v = map.get(edge.v);
                G[u].add(new NodeInfo(v, edge.w));
                G[v].add(new NodeInfo(u, edge.w));
            }
        }
//        mapCreated = 1;
    }

    // 单源最短路（ALL）
    public void spfaAlgo(int start){
        if(Start != start){
            clearAll();
            Start = start;
        }
        if(mapCreated == -1) mapCreate();

        if(map.get(start) == null){
            System.out.println("不存在的起始点 : " + start + " , 不能计算单源最短路");
            return ;
        }



        dist = new double[nodeSize + 1];
        previous = new int[nodeSize + 1];
        for(int i = 0; i <= nodeSize; i++) dist[i] = -1;
        Queue<NodeInfo> queue = new ArrayDeque<>();


        int startP = map.get(Start);
//        int startP = start;
        dist[startP] = 0.0;
        queue.add(new NodeInfo(startP, 0.0));

        while(!queue.isEmpty()){
            NodeInfo nodeInfo = queue.poll();
            int u = nodeInfo.u;
            double w = nodeInfo.w;

            for(int i = 0; i < G[u].size(); i++){
                double nw =  G[u].get(i).w + w;
                int v = G[u].get(i).u;
                if(nw < dist[v] || dist[v] < 0){
                    dist[v] = nw;
                    previous[v] = u;
                    queue.add(new NodeInfo(v, nw));
                }
            }
        }
        spfaed = 1;

    }

//    public static void main(String[] args) throws Exception {
//        try{
//            SPFA spfa = new SPFA();
//            spfa.readData(CONST_NUM.MapData);
//            spfa.spfaAlgo(1);
//            System.out.println(spfa.dist(3));
//            System.out.println(spfa.passpoint(3));
//        }catch(Exception e){
//            e.printStackTrace();
//        }
//    }
}

class NodeInfo{
    int u;
    double w;
    NodeInfo(int u, double w){
        this.u = u;
        this.w = w;
    }
}

class Node {
    int u, v;
    double w;
    Node(int x, int y, double w){
        this.u = x;
        this.v = y;
        this.w = w;
    }
}