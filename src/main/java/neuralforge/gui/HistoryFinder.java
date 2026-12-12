package neuralforge.gui;

import java.io.File;

public class HistoryFinder{

    private static final String[] DEFAULT_CANDIDATES = {
        "results/mnist_tuned_history.csv",
        "results/mnist_history.csv"
    };

    private HistoryFinder(){
    }

    public static String find(String modelPath){
        return find(modelPath, DEFAULT_CANDIDATES);
    }

    public static String find(String modelPath, String[] candidates){
        File model = new File(modelPath);
        boolean modelKnown = model.isFile();

        String best = null;
        long bestGap = Long.MAX_VALUE;

        for(String candidate : candidates){
            File file = new File(candidate);
            if(!file.isFile()){
                continue;
            }

            long gap = modelKnown ? Math.abs(file.lastModified() - model.lastModified()) : -file.lastModified();
            if(best == null || gap < bestGap){
                best = candidate;
                bestGap = gap;
            }
        }
        return best;
    }
}
