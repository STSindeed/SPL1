package neuralforge.search;

import neuralforge.data.Shuffler;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;

public final class StratifiedKFold{

    private StratifiedKFold(){
    }

    public static int[] assign(int[] labels, int classCount, int k, long seed){
        int n = labels.length;
        if(k < 2){
            throw new IllegalArgumentException("cross-validation needs at least 2 folds, got " + k);
        }
        if(k > n){
            throw new IllegalArgumentException("there are only " + n + " samples, not enough for " + k + " folds");
        }

        List<List<Integer>> byClass = new ArrayList<>();
        for(int c = 0; c < classCount; c++){
            byClass.add(new ArrayList<Integer>());
        }
        for(int i = 0; i < n; i++){
            if(labels[i] < 0 || labels[i] >= classCount){
                throw new IllegalArgumentException("sample " + i + " has the label " + labels[i] + ", but there are " + classCount + " classes");
            }
            byClass.get(labels[i]).add(i);
        }

        Random rng = new Random(seed);
        int[] fold = new int[n];
        int next = 0;
        for(int c = 0; c < classCount; c++){
            List<Integer> members = byClass.get(c);

            int[] order = new int[members.size()];
            for(int i = 0; i < order.length; i++){
                order[i] = members.get(i);
            }
            Shuffler.shuffle(order, rng);

            for(int sample : order){
                fold[sample] = next;
                next = (next + 1) % k;
            }
        }
        return fold;
    }

    public static int[][] folds(int[] labels, int classCount, int k, long seed){
        int[] assignment = assign(labels, classCount, k, seed);

        int[] sizes = new int[k];
        for(int f : assignment){
            sizes[f]++;
        }
        int[][] folds = new int[k][];
        for(int f = 0; f < k; f++){
            folds[f] = new int[sizes[f]];
        }
        int[] filled = new int[k];
        for(int i = 0; i < assignment.length; i++){
            folds[assignment[i]][filled[assignment[i]]++] = i;
        }
        return folds;
    }
}
