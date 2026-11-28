package neuralforge.experiment;

import neuralforge.math.Parallel;
import java.util.List;
import static neuralforge.TestHelper.*;

public class BenchmarkTest{

    public static void main(String[] args){
        int before = Parallel.getThreads();
        try{
            testMultiply();
            testThreadsAreRestored();
            testTrainingStep();
            testFormats();
        }finally{
            Parallel.setThreads(before);
        }
        finish();
    }

    private static final int[][] SHAPES = {{8, 8, 8}, {5, 70, 3}};

    private static void testMultiply(){
        List<Benchmark.MultiplyRow> rows = Benchmark.multiply(SHAPES, new int[]{2, 3}, 0.05);
        check("a row for every shape", rows.size() == 2);
        check("the shape text", rows.get(0).shape().equals("8x8 * 8x8") && rows.get(1).shape().equals("5x70 * 70x3"));

        boolean positive = true;
        boolean identical = true;
        for(Benchmark.MultiplyRow row : rows){
            positive &= row.getTextbook() > 0 && row.getPrevious() > 0 && row.getBlocked() > 0 && row.getThreaded().length == 2;
            for(double speed : row.getThreaded()){
                positive &= speed > 0;
            }
            identical &= row.isIdentical();
        }
        check("every speed is positive", positive);
        check("all ways of calculating give exactly the same numbers, also on 2 and 3 threads", identical);
    }

    private static void testThreadsAreRestored(){
        Parallel.setThreads(3);
        Benchmark.multiply(new int[][]{{4, 4, 4}}, new int[]{2}, 0.03);
        check("the thread number is back after multiply()", Parallel.getThreads() == 3);

        Benchmark.trainingStep("x", new int[]{8, 6, 3}, 4, 3, 2);
        check("and after trainingStep()", Parallel.getThreads() == 3);
        Parallel.setThreads(1);
    }

    private static void testTrainingStep(){
        Benchmark.StepResult step = Benchmark.trainingStep("tiny", new int[]{16, 8, 4}, 8, 6, 2);
        check("name, batch and threads", step.getName().equals("tiny") && step.getBatchSize() == 8 && step.getThreads() == 2);
        check("every phase takes time", step.getForwardMs() > 0 && step.getBackwardMs() > 0 && step.getOptimizerMs() > 0 && step.getLossMs() >= 0);
        check("the total is the sum of the phases", near(step.getTotalMs(), step.getForwardMs() + step.getLossMs() + step.getBackwardMs() + step.getOptimizerMs(), 1e-12));
        check("the epoch time follows from the step time: 100 examples in batches of 8 are 13 steps",
            near(step.epochSeconds(100), step.getTotalMs() * 13 / 1000.0, 1e-12));
        check("an epoch of the exact batch count", near(step.epochSeconds(16), step.getTotalMs() * 2 / 1000.0, 1e-12));

        Benchmark.StepResult noHidden = Benchmark.trainingStep("logistic", new int[]{10, 3}, 4, 4, 1);
        check("a network without hidden layers works too", noHidden.getTotalMs() > 0);
    }

    private static void testFormats(){
        int[] threadCounts = {2};
        List<Benchmark.MultiplyRow> rows = Benchmark.multiply(SHAPES, threadCounts, 0.03);
        String table = Benchmark.formatMultiply(rows, threadCounts);
        check("the table has its columns", table.contains("textbook") && table.contains("before") && table.contains("blocked") && table.contains("2 thr.") && table.contains("identical"));
        check("one line for every shape", table.contains("8x8 * 8x8") && table.contains("5x70 * 70x3"));
        check("it says the results are identical", table.contains("  yes") && !table.contains("  NO"));

        String steps = Benchmark.formatSteps(java.util.Arrays.asList(Benchmark.trainingStep("tiny net", new int[]{8, 4, 2}, 4, 3, 1)), 60000);
        check("the step table has its columns and the epoch time", steps.contains("forward") && steps.contains("backward") && steps.contains("optimizer")
            && steps.contains("epoch (s)") && steps.contains("tiny net") && steps.contains("60000 examples"));
    }
}
