package neuralforge.experiment;

import neuralforge.activation.ReLU;
import neuralforge.activation.Softmax;
import neuralforge.init.HeInitializer;
import neuralforge.init.XavierInitializer;
import neuralforge.layer.DenseLayer;
import neuralforge.loss.CrossEntropy;
import neuralforge.loss.Loss;
import neuralforge.math.Matrix;
import neuralforge.math.Parallel;
import neuralforge.network.NeuralNetwork;
import neuralforge.optimizer.Optimizer;
import neuralforge.optimizer.OptimizerFactory;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Random;

public final class Benchmark{

    public static class MultiplyRow{

        private final int n;
        private final int m;
        private final int p;
        private final double textbook;
        private final double previous;
        private final double blocked;
        private final double[] threaded;
        private final boolean identical;

        MultiplyRow(int n, int m, int p, double textbook, double previous, double blocked, double[] threaded, boolean identical){
            this.n = n;
            this.m = m;
            this.p = p;
            this.textbook = textbook;
            this.previous = previous;
            this.blocked = blocked;
            this.threaded = threaded;
            this.identical = identical;
        }

        public String shape(){
            return n + "x" + m + " * " + m + "x" + p;
        }

        public double getTextbook(){
            return textbook;
        }

        public double getPrevious(){
            return previous;
        }

        public double getBlocked(){
            return blocked;
        }

        public double[] getThreaded(){
            return threaded.clone();
        }

        public boolean isIdentical(){
            return identical;
        }
    }

    public static class StepResult{

        private final String name;
        private final int batchSize;
        private final int threads;
        private final double forwardMs;
        private final double lossMs;
        private final double backwardMs;
        private final double optimizerMs;

        StepResult(String name, int batchSize, int threads, double forwardMs, double lossMs, double backwardMs, double optimizerMs){
            this.name = name;
            this.batchSize = batchSize;
            this.threads = threads;
            this.forwardMs = forwardMs;
            this.lossMs = lossMs;
            this.backwardMs = backwardMs;
            this.optimizerMs = optimizerMs;
        }

        public String getName(){
            return name;
        }

        public int getBatchSize(){
            return batchSize;
        }

        public int getThreads(){
            return threads;
        }

        public double getForwardMs(){
            return forwardMs;
        }

        public double getLossMs(){
            return lossMs;
        }

        public double getBackwardMs(){
            return backwardMs;
        }

        public double getOptimizerMs(){
            return optimizerMs;
        }

        public double getTotalMs(){
            return forwardMs + lossMs + backwardMs + optimizerMs;
        }

        public double epochSeconds(int samples){
            return getTotalMs() * Math.ceil((double) samples / batchSize) / 1000.0;
        }
    }

    private Benchmark(){
    }

    public static List<MultiplyRow> multiply(int[][] shapes, int[] threadCounts, double secondsPerCase){
        int previousThreads = Parallel.getThreads();
        List<MultiplyRow> rows = new ArrayList<>();
        try{
            Random rng = new Random(1);
            for(int[] shape : shapes){
                final int n = shape[0];
                final int m = shape[1];
                final int p = shape[2];
                final Matrix a = Matrix.randomUniform(n, m, -1, 1, rng);
                final Matrix b = Matrix.randomUniform(m, p, -1, 1, rng);
                double flops = 2.0 * n * m * p;

                double[] reference = new double[n * p];
                multiplyPrevious(a.toArray(), b.toArray(), reference, n, m, p);
                boolean identical = true;

                double[] ad = a.toArray();
                double[] bd = b.toArray();

                double textbook = gflops(flops, secondsPerCase, () -> multiplyTextbook(ad, bd, new double[n * p], n, m, p));
                double[] textbookResult = new double[n * p];
                multiplyTextbook(ad, bd, textbookResult, n, m, p);
                identical &= java.util.Arrays.equals(textbookResult, reference);

                double previous = gflops(flops, secondsPerCase, () -> multiplyPrevious(ad, bd, new double[n * p], n, m, p));

                Parallel.setThreads(1);
                double blocked = gflops(flops, secondsPerCase, () -> a.multiply(b));
                identical &= java.util.Arrays.equals(a.multiply(b).toArray(), reference);

                double[] threaded = new double[threadCounts.length];
                for(int t = 0; t < threadCounts.length; t++){
                    Parallel.setThreads(threadCounts[t]);
                    threaded[t] = gflops(flops, secondsPerCase, () -> a.multiply(b));
                    identical &= java.util.Arrays.equals(a.multiply(b).toArray(), reference);
                }
                Parallel.setThreads(1);
                rows.add(new MultiplyRow(n, m, p, textbook, previous, blocked, threaded, identical));
            }
        }finally{
            Parallel.setThreads(previousThreads);
        }
        return rows;
    }

    public static StepResult trainingStep(String name, int[] layerSizes, int batchSize, int steps, int threads){
        int previousThreads = Parallel.getThreads();
        try{
            Parallel.setThreads(threads);
            Random rng = new Random(1);
            NeuralNetwork net = new NeuralNetwork();
            for(int i = 0; i + 1 < layerSizes.length; i++){
                boolean last = i + 2 == layerSizes.length;
                net.addLayer(new DenseLayer(layerSizes[i], layerSizes[i + 1], last ? new Softmax() : new ReLU(),
                    last ? new XavierInitializer() : new HeInitializer(), rng));
            }
            Optimizer optimizer = OptimizerFactory.create("adam");
            Loss loss = new CrossEntropy();

            int inputs = layerSizes[0];
            int classes = layerSizes[layerSizes.length - 1];
            Matrix x = Matrix.randomUniform(batchSize, inputs, 0, 1, rng);
            Matrix y = Matrix.zeros(batchSize, classes);
            for(int i = 0; i < batchSize; i++){
                y.set(i, i % classes, 1.0);
            }

            long forward = 0;
            long lossTime = 0;
            long backward = 0;
            long update = 0;
            int warmUp = Math.max(3, steps / 2);
            for(int step = 0; step < warmUp + steps; step++){
                long t0 = System.nanoTime();
                Matrix output = net.forward(x);
                long t1 = System.nanoTime();
                Matrix gradient = loss.gradient(output, y);
                long t2 = System.nanoTime();
                for(int i = net.getLayers().size() - 1; i >= 0; i--){

                    gradient = net.getLayers().get(i).backward(gradient, i > 0);
                }
                long t3 = System.nanoTime();
                for(DenseLayer layer : net.getLayers()){
                    optimizer.update(layer);
                }
                long t4 = System.nanoTime();
                if(step >= warmUp){
                    forward += t1 - t0;
                    lossTime += t2 - t1;
                    backward += t3 - t2;
                    update += t4 - t3;
                }
            }
            double scale = 1e6 * steps;
            return new StepResult(name, batchSize, threads, forward / scale, lossTime / scale, backward / scale, update / scale);
        }finally{
            Parallel.setThreads(previousThreads);
        }
    }

    private static double gflops(double flops, double seconds, Runnable work){

        long warmEnd = System.nanoTime() + (long) (seconds * 0.2 * 1e9);
        do{
            work.run();
        }while(System.nanoTime() < warmEnd);

        double best = 0.0;
        for(int part = 0; part < 5; part++){
            long end = System.nanoTime() + (long) (seconds / 5 * 1e9);
            long start = System.nanoTime();
            long count = 0;
            do{
                work.run();
                count++;
            }while(System.nanoTime() < end);
            double elapsed = (System.nanoTime() - start) / 1e9;
            best = Math.max(best, flops * count / elapsed / 1e9);
        }
        return best;
    }

    static void multiplyTextbook(double[] a, double[] b, double[] c, int n, int m, int p){
        for(int i = 0; i < n; i++){
            for(int j = 0; j < p; j++){
                double sum = 0.0;
                for(int k = 0; k < m; k++){
                    sum += a[i * m + k] * b[k * p + j];
                }
                c[i * p + j] = sum;
            }
        }
    }

    static void multiplyPrevious(double[] a, double[] b, double[] c, int n, int m, int p){
        for(int i = 0; i < n; i++){
            for(int k = 0; k < m; k++){
                double x = a[i * m + k];
                for(int j = 0; j < p; j++){
                    c[i * p + j] += x * b[k * p + j];
                }
            }
        }
    }

    public static String formatMultiply(List<MultiplyRow> rows, int[] threadCounts){
        StringBuilder sb = new StringBuilder();
        sb.append(String.format("%-24s %9s %9s %9s", "matrix product (GFLOPS)", "textbook", "before", "blocked"));
        for(int t : threadCounts){
            sb.append(String.format(" %8s", t + " thr."));
        }
        sb.append("  identical\n");
        for(MultiplyRow row : rows){
            sb.append(String.format(Locale.US, "%-24s %9.2f %9.2f %9.2f", row.shape(), row.textbook, row.previous, row.blocked));
            for(double speed : row.threaded){
                sb.append(String.format(Locale.US, " %8.2f", speed));
            }
            sb.append(row.identical ? "  yes\n" : "  NO\n");
        }
        sb.append("textbook: i-j-k loops. before: i-k-j loops. blocked: the version in Matrix.multiply with 1 thread.\n");
        sb.append("\"identical\": all ways give exactly the same numbers, in every bit.\n");
        return sb.toString();
    }

    public static String formatSteps(List<StepResult> steps, int samples){
        StringBuilder sb = new StringBuilder();
        sb.append(String.format("%-22s %5s %5s %8s %6s %9s %9s %8s %10s\n", "training step (ms)", "batch", "thr.", "forward", "loss", "backward", "optimizer", "total",
            "epoch (s)"));
        for(StepResult step : steps){
            sb.append(String.format(Locale.US, "%-22s %5d %5d %8.2f %6.2f %9.2f %9.2f %8.2f %10.1f\n", step.name, step.batchSize, step.threads,
                step.forwardMs, step.lossMs, step.backwardMs, step.optimizerMs, step.getTotalMs(), step.epochSeconds(samples)));
        }
        sb.append("epoch (s): the time of one epoch over ").append(samples).append(" examples, from the time of one step.\n");
        return sb.toString();
    }
}
