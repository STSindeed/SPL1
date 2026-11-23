package neuralforge.search;

import java.util.Arrays;
import static neuralforge.TestHelper.*;

public class StratifiedKFoldTest{

    public static void main(String[] args){
        testPartition();
        testFoldSizes();
        testClassBalance();
        testImbalancedData();
        testSmallClass();
        testLeaveOneOut();
        testReproducible();
        testAssignAgreesWithFolds();
        testErrors();
        finish();
    }

    private static int[] labels(int... counts){
        int n = 0;
        for(int c : counts){
            n += c;
        }
        int[] labels = new int[n];
        int i = 0;
        for(int c = 0; c < counts.length; c++){
            for(int k = 0; k < counts[c]; k++){
                labels[i++] = c;
            }
        }
        return labels;
    }

    private static int count(int[] fold, int[] labels, int classNumber){
        int n = 0;
        for(int position : fold){
            if(labels[position] == classNumber){
                n++;
            }
        }
        return n;
    }

    private static void testPartition(){
        int[] labels = labels(30, 20, 10);
        int[][] folds = StratifiedKFold.folds(labels, 3, 5, 1);
        check("k folds", folds.length == 5);

        int[] seen = new int[labels.length];
        boolean ascending = true;
        for(int[] fold : folds){
            for(int i = 0; i < fold.length; i++){
                seen[fold[i]]++;
                if(i > 0 && fold[i] <= fold[i - 1]){
                    ascending = false;
                }
            }
        }
        boolean exactlyOnce = true;
        for(int s : seen){
            exactlyOnce &= s == 1;
        }
        check("every sample is in exactly one fold", exactlyOnce);
        check("positions are in ascending order", ascending);
    }

    private static void testFoldSizes(){
        check("10 samples in 3 folds: 4, 3, 3", sortedSizes(StratifiedKFold.folds(labels(6, 4), 2, 3, 1)).equals("[3, 3, 4]"));

        boolean ok = true;
        for(int n = 10; n <= 60; n += 7){
            for(int k = 2; k <= 9; k++){
                int[][] folds = StratifiedKFold.folds(labels(n / 2, n - n / 2), 2, k, 5);
                int min = Integer.MAX_VALUE;
                int max = 0;
                for(int[] fold : folds){
                    min = Math.min(min, fold.length);
                    max = Math.max(max, fold.length);
                }
                ok &= max - min <= 1;
            }
        }
        check("fold sizes differ by at most 1 for many n and k", ok);
    }

    private static String sortedSizes(int[][] folds){
        int[] sizes = new int[folds.length];
        for(int i = 0; i < sizes.length; i++){
            sizes[i] = folds[i].length;
        }
        Arrays.sort(sizes);
        return Arrays.toString(sizes);
    }

    private static void testClassBalance(){
        int[] labels = labels(53, 31, 17, 9);
        int[][] folds = StratifiedKFold.folds(labels, 4, 5, 3);
        boolean balanced = true;
        for(int c = 0; c < 4; c++){
            int min = Integer.MAX_VALUE;
            int max = 0;
            for(int[] fold : folds){
                int n = count(fold, labels, c);
                min = Math.min(min, n);
                max = Math.max(max, n);
            }
            balanced &= max - min <= 1;
        }
        check("class counts per fold differ by at most 1", balanced);
    }

    private static void testImbalancedData(){
        int[] labels = labels(90, 10);
        int[][] folds = StratifiedKFold.folds(labels, 2, 5, 9);
        boolean ok = true;
        for(int[] fold : folds){
            ok &= count(fold, labels, 1) == 2 && count(fold, labels, 0) == 18;
        }
        check("the rare class is in every fold with 2 samples", ok);
    }

    private static void testSmallClass(){
        int[] labels = labels(37, 3);
        int[][] folds = StratifiedKFold.folds(labels, 2, 5, 2);
        int foldsWithClass = 0;
        boolean atMostOne = true;
        for(int[] fold : folds){
            int n = count(fold, labels, 1);
            if(n > 0){
                foldsWithClass++;
            }
            atMostOne &= n <= 1;
        }
        check("3 samples of a class go to 3 different folds", foldsWithClass == 3 && atMostOne);
    }

    private static void testLeaveOneOut(){
        int[][] folds = StratifiedKFold.folds(labels(5, 5), 2, 10, 1);
        boolean ones = true;
        for(int[] fold : folds){
            ones &= fold.length == 1;
        }
        check("k equal to n: one sample per fold", ones && folds.length == 10);
    }

    private static void testReproducible(){
        int[] labels = labels(40, 30);
        int[] a = StratifiedKFold.assign(labels, 2, 5, 11);
        int[] b = StratifiedKFold.assign(labels, 2, 5, 11);
        int[] c = StratifiedKFold.assign(labels, 2, 5, 12);
        check("same seed, same folds", Arrays.equals(a, b));
        check("another seed, other folds", !Arrays.equals(a, c));
    }

    private static void testAssignAgreesWithFolds(){
        int[] labels = labels(12, 8);
        int[] assignment = StratifiedKFold.assign(labels, 2, 4, 6);
        int[][] folds = StratifiedKFold.folds(labels, 2, 4, 6);
        boolean same = true;
        for(int f = 0; f < folds.length; f++){
            for(int position : folds[f]){
                same &= assignment[position] == f;
            }
        }
        check("folds() lists the samples that assign() gave to each fold", same);
    }

    private static void testErrors(){
        expectThrows("one fold", () -> StratifiedKFold.folds(labels(5, 5), 2, 1, 1));
        expectThrows("zero folds", () -> StratifiedKFold.folds(labels(5, 5), 2, 0, 1));
        expectThrows("more folds than samples", () -> StratifiedKFold.folds(labels(2, 2), 2, 5, 1));
        expectThrows("label outside the classes", () -> StratifiedKFold.folds(new int[]{0, 1, 2, 0}, 2, 2, 1));
        expectThrows("negative label", () -> StratifiedKFold.folds(new int[]{0, -1, 1, 0}, 2, 2, 1));
    }
}
