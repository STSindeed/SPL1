package neuralforge.training;

import neuralforge.activation.ReLU;
import neuralforge.activation.Softmax;
import neuralforge.augment.BatchAugmenter;
import neuralforge.data.Dataset;
import neuralforge.init.HeInitializer;
import neuralforge.init.XavierInitializer;
import neuralforge.layer.DenseLayer;
import neuralforge.loss.CrossEntropy;
import neuralforge.math.Matrix;
import neuralforge.network.NeuralNetwork;
import neuralforge.optimizer.OptimizerFactory;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;
import static neuralforge.TestHelper.*;

public class AugmentationHookTest{

    public static void main(String[] args){
        testCalledForEveryBatch();
        testOnlyTrainingData();
        testItIsUsed();
        testRemoving();
        testDatasetIsNotChanged();
        finish();
    }

    private static Dataset blobs(int perClass, long seed){
        Random rng = new Random(seed);
        double[][] centers = {{-2, -2}, {2, -2}, {0, 2.5}};
        Matrix x = new Matrix(perClass * 3, 2);
        int[] labels = new int[perClass * 3];
        for(int c = 0; c < 3; c++){
            for(int k = 0; k < perClass; k++){
                int row = c * perClass + k;
                x.set(row, 0, centers[c][0] + rng.nextGaussian() * 0.6);
                x.set(row, 1, centers[c][1] + rng.nextGaussian() * 0.6);
                labels[row] = c;
            }
        }
        return new Dataset(x, labels, new String[]{"a", "b", "c"});
    }

    private static final java.util.Map<Trainer, NeuralNetwork> networks = new java.util.IdentityHashMap<>();

    private static Trainer trainer(long seed){
        Random rng = new Random(seed);
        NeuralNetwork net = new NeuralNetwork();
        net.addLayer(new DenseLayer(2, 12, new ReLU(), new HeInitializer(), rng));
        net.addLayer(new DenseLayer(12, 3, new Softmax(), new XavierInitializer(), rng));
        Trainer trainer = new Trainer(net, new CrossEntropy(), OptimizerFactory.create("adam"), new Random(seed + 1));
        networks.put(trainer, net);
        return trainer;
    }

    private static class Counter implements BatchAugmenter{

        final List<Integer> sizes = new ArrayList<>();

        @Override
        public Matrix augment(Matrix batch){
            sizes.add(batch.rows());
            return batch;
        }
    }

    private static void testCalledForEveryBatch(){
        Dataset train = blobs(20, 1);
        Trainer trainer = trainer(2);
        Counter counter = new Counter();
        trainer.setAugmenter(counter);

        trainer.train(train, null, 3, 16, 0);

        check("4 batches in each of 3 epochs, got " + counter.sizes.size(), counter.sizes.size() == 12);
        int total = 0;
        for(int size : counter.sizes){
            total += size;
        }
        check("every example is given once per epoch", total == 180);
        check("the batches are at most the batch size", counter.sizes.stream().allMatch(s -> s <= 16));
        check("the last batch of an epoch is the small one", counter.sizes.get(3) == 12);
    }

    private static void testOnlyTrainingData(){
        Dataset train = blobs(20, 3);
        Dataset validation = blobs(10, 4);
        Trainer trainer = trainer(5);
        Counter counter = new Counter();
        trainer.setAugmenter(counter);

        trainer.train(train, validation, 2, 20, 0);
        check("only the training batches were given, got " + counter.sizes, counter.sizes.size() == 6);

        int before = counter.sizes.size();
        trainer.evaluate(validation);
        trainer.evaluate(train);
        check("evaluate does not call the augmenter", counter.sizes.size() == before);
    }

    private static void testItIsUsed(){
        Dataset train = blobs(40, 6);

        Trainer normal = trainer(7);
        Matrix start = firstWeights(normal);
        normal.train(train, null, 5, 20, 0);
        check("without an augmenter the first layer learns", !firstWeights(normal).approxEquals(start, 0.0));

        Trainer blind = trainer(7);
        blind.setAugmenter(batch -> new Matrix(batch.rows(), batch.cols()));
        Matrix blindStart = firstWeights(blind);
        blind.train(train, null, 5, 20, 0);
        check("with zeroed examples the first layer weights do not change at all", firstWeights(blind).approxEquals(blindStart, 0.0));

        Trainer shifted = trainer(7);
        shifted.setAugmenter(batch -> batch.add(Matrix.filled(batch.rows(), batch.cols(), 0.7)));
        shifted.train(train, null, 5, 20, 0);
        check("an augmenter that shifts the data gives a different model", !firstWeights(shifted).approxEquals(firstWeights(normal), 1e-9));
    }

    private static Matrix firstWeights(Trainer trainer){
        return trainerNetwork(trainer).getLayers().get(0).getWeights().copy();
    }

    private static NeuralNetwork trainerNetwork(Trainer trainer){
        return networks.get(trainer);
    }

    private static void testRemoving(){
        Dataset train = blobs(20, 8);
        Trainer trainer = trainer(9);
        Counter counter = new Counter();
        trainer.setAugmenter(counter);
        trainer.setAugmenter(null);
        trainer.train(train, null, 2, 20, 0);
        check("with the augmenter removed it is not called", counter.sizes.isEmpty());
    }

    private static void testDatasetIsNotChanged(){
        Dataset train = blobs(20, 10);
        Matrix before = train.getFeatures().copy();
        Trainer trainer = trainer(11);
        trainer.setAugmenter(batch -> batch.scale(0.0));
        trainer.train(train, null, 2, 20, 0);
        check("the training data is the same after training with an augmenter", train.getFeatures().approxEquals(before, 0.0));
    }
}
