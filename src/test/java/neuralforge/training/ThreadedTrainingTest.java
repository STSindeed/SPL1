package neuralforge.training;

import neuralforge.activation.ReLU;
import neuralforge.activation.Softmax;
import neuralforge.augment.ImageAugmenter;
import neuralforge.data.Dataset;
import neuralforge.init.HeInitializer;
import neuralforge.init.XavierInitializer;
import neuralforge.layer.DenseLayer;
import neuralforge.loss.CrossEntropy;
import neuralforge.math.Matrix;
import neuralforge.math.Parallel;
import neuralforge.network.NeuralNetwork;
import neuralforge.optimizer.OptimizerFactory;
import java.util.Random;
import static neuralforge.TestHelper.*;

public class ThreadedTrainingTest{

    public static void main(String[] args){
        int before = Parallel.getThreads();
        try{
            testSameModelOnAnyNumberOfThreads();
            testWithAugmentationAndDropout();
        }finally{
            Parallel.setThreads(before);
        }
        finish();
    }

    private static Dataset images(int count, long seed){
        Random rng = new Random(seed);
        Matrix x = new Matrix(count, 784);
        int[] labels = new int[count];
        for(int i = 0; i < count; i++){
            labels[i] = i % 5;
            for(int j = 0; j < 784; j++){

                x.set(i, j, Math.min(1.0, rng.nextDouble() * 0.5 + (j % 5 == labels[i] ? 0.5 : 0.0)));
            }
        }
        return new Dataset(x, labels, new String[]{"a", "b", "c", "d", "e"});
    }

    private static NeuralNetwork network(long seed, double dropout){
        Random rng = new Random(seed);
        NeuralNetwork net = new NeuralNetwork();
        net.addLayer(new DenseLayer(784, 64, new ReLU(), new HeInitializer(), rng));
        net.addLayer(new DenseLayer(64, 32, new ReLU(), new HeInitializer(), rng));
        net.addLayer(new DenseLayer(32, 5, new Softmax(), new XavierInitializer(), rng));
        if(dropout > 0.0){
            net.enableDropout(dropout, new Random(seed + 1));
        }
        return net;
    }

    private static NeuralNetwork train(int threads, double dropout, boolean augment){
        Parallel.setThreads(threads);
        Dataset data = images(192, 1);
        NeuralNetwork net = network(2, dropout);
        Trainer trainer = new Trainer(net, new CrossEntropy(), OptimizerFactory.create("adam"), new Random(3));
        if(augment){
            trainer.setAugmenter(new ImageAugmenter(28, 2, 8, 0.1, 4));
        }
        trainer.train(data, null, 3, 64, 0);
        return net;
    }

    private static boolean sameWeights(NeuralNetwork a, NeuralNetwork b){
        boolean same = true;
        for(int i = 0; i < a.getLayers().size(); i++){
            same &= java.util.Arrays.equals(a.getLayers().get(i).getWeights().toArray(), b.getLayers().get(i).getWeights().toArray());
            same &= java.util.Arrays.equals(a.getLayers().get(i).getBiases().toArray(), b.getLayers().get(i).getBiases().toArray());
        }
        return same;
    }

    private static void testSameModelOnAnyNumberOfThreads(){
        NeuralNetwork one = train(1, 0.0, false);
        boolean learned = !sameWeights(one, network(2, 0.0));
        check("the network changed during training", learned);

        boolean same = true;
        for(int threads : new int[]{2, 3, 4, 8}){
            same &= sameWeights(one, train(threads, 0.0, false));
        }
        check("every weight and bias is exactly the same after training on 2, 3, 4 and 8 threads", same);
        Parallel.setThreads(1);
    }

    private static void testWithAugmentationAndDropout(){
        NeuralNetwork one = train(1, 0.2, true);
        NeuralNetwork four = train(4, 0.2, true);
        check("with dropout and augmentation the model is the same on 1 and 4 threads", sameWeights(one, four));
        Parallel.setThreads(1);
    }
}
