package neuralforge.training;

import neuralforge.augment.BatchAugmenter;
import neuralforge.data.Dataset;
import neuralforge.data.Shuffler;
import neuralforge.layer.DenseLayer;
import neuralforge.loss.Loss;
import neuralforge.math.Matrix;
import neuralforge.network.NeuralNetwork;
import neuralforge.optimizer.Optimizer;
import java.util.List;
import java.util.Locale;
import java.util.Random;

public class Trainer{

    private static final int EVALUATION_CHUNK = 1000;

    private final NeuralNetwork network;
    private final Loss loss;
    private final Optimizer optimizer;
    private final Random rng;

    private EarlyStopping earlyStopping;

    private BatchAugmenter augmenter;

    public Trainer(NeuralNetwork network, Loss loss, Optimizer optimizer, Random rng){
        this.network = network;
        this.loss = loss;
        this.optimizer = optimizer;
        this.rng = rng;
    }

    public void setEarlyStopping(EarlyStopping earlyStopping){
        this.earlyStopping = earlyStopping;
    }

    public void setAugmenter(BatchAugmenter augmenter){
        this.augmenter = augmenter;
    }

    public EarlyStopping getEarlyStopping(){
        return earlyStopping;
    }

    public TrainingHistory train(Dataset trainSet, Dataset validationSet, int epochs, int batchSize, int printEvery){
        if(epochs <= 0 || batchSize <= 0){
            throw new IllegalArgumentException("epochs and batchSize must be positive");
        }
        checkFits(trainSet);
        if(validationSet != null){
            checkFits(validationSet);
        }
        if(earlyStopping != null){
            if(validationSet == null){
                throw new IllegalArgumentException("early stopping watches the validation set, so a validation set is needed");
            }
            earlyStopping.reset();
        }

        int n = trainSet.size();
        Matrix features = trainSet.getFeatures();
        Matrix targets = trainSet.getTargets();
        int[] labels = trainSet.getLabels();

        List<DenseLayer> layers = network.getLayers();
        DenseLayer lastLayer = layers.get(layers.size() - 1);

        int[] order = Shuffler.range(n);
        TrainingHistory history = new TrainingHistory(epochs);

        try{
            for(int epoch = 0; epoch < epochs; epoch++){
                long startTime = System.nanoTime();

                optimizer.startEpoch(epoch);
                double rate = optimizer.learningRate();

                Shuffler.shuffle(order, rng);

                network.setTraining(true);

                double lossSum = 0.0;
                int correct = 0;

                for(int start = 0; start < n; start += batchSize){
                    int end = Math.min(start + batchSize, n);

                    Matrix batchFeatures = features.selectRows(order, start, end);
                    if(augmenter != null){
                        batchFeatures = augmenter.augment(batchFeatures);
                    }
                    Matrix batchTargets = targets.selectRows(order, start, end);

                    double batchLoss = network.trainBatch(batchFeatures, batchTargets, loss, optimizer);

                    lossSum += batchLoss * (end - start);

                    int[] guessed = lastLayer.getLastOutput().argmaxRows();
                    for(int k = 0; k < guessed.length; k++){
                        if(guessed[k] == labels[order[start + k]]){
                            correct++;
                        }
                    }
                }

                network.setTraining(false);

                double epochLoss = lossSum / n;
                double epochAccuracy = (double) correct / n;

                double validationLoss = Double.NaN;
                double validationAccuracy = Double.NaN;
                if(validationSet != null){
                    Evaluation result = evaluate(validationSet);
                    validationLoss = result.getLoss();
                    validationAccuracy = result.getAccuracy();
                }

                double seconds = (System.nanoTime() - startTime) / 1e9;
                history.record(epochLoss, epochAccuracy, validationLoss, validationAccuracy, seconds, rate);

                boolean lastEpoch = epoch == epochs - 1;
                if(printEvery > 0 && ((epoch + 1) % printEvery == 0 || lastEpoch)){
                    printEpoch(epoch + 1, epochs, rate, epochLoss, epochAccuracy, validationLoss, validationAccuracy, seconds);
                }

                if(earlyStopping != null && earlyStopping.update(epoch + 1, validationLoss, validationAccuracy, network)){
                    if(printEvery > 0){
                        System.out.println(String.format(Locale.US, "early stopping after epoch %d: no improvement for %d epochs, best epoch was %d",
                            epoch + 1, earlyStopping.getPatience(), earlyStopping.getBestEpoch()));
                    }
                    break;
                }
            }
        }finally{

            network.setTraining(false);
        }

        if(earlyStopping != null && earlyStopping.restoreBest(network)){

            if(printEvery > 0 && earlyStopping.getBestEpoch() != history.epochCount()){
                System.out.println("weights of epoch " + earlyStopping.getBestEpoch() + " restored");
            }
        }
        return history;
    }

    public Evaluation evaluate(Dataset data){
        checkFits(data);

        network.setTraining(false);

        int n = data.size();
        Matrix features = data.getFeatures();
        Matrix targets = data.getTargets();
        int[] labels = data.getLabels();

        int[] rows = Shuffler.range(n);
        int[] predictions = new int[n];
        double lossSum = 0.0;
        int correct = 0;

        for(int start = 0; start < n; start += EVALUATION_CHUNK){
            int end = Math.min(start + EVALUATION_CHUNK, n);

            Matrix output = network.forward(features.selectRows(rows, start, end));
            lossSum += loss.compute(output, targets.selectRows(rows, start, end)) * (end - start);

            int[] guessed = output.argmaxRows();
            for(int k = 0; k < guessed.length; k++){
                predictions[start + k] = guessed[k];
                if(guessed[k] == labels[start + k]){
                    correct++;
                }
            }
        }
        return new Evaluation(lossSum / n, (double) correct / n, predictions);
    }

    private void checkFits(Dataset data){
        List<DenseLayer> layers = network.getLayers();
        if(layers.isEmpty()){
            throw new IllegalStateException("the network has no layers");
        }
        int inputs = layers.get(0).inputSize();
        int outputs = layers.get(layers.size() - 1).outputSize();

        if(data.featureCount() != inputs){
            throw new IllegalArgumentException("the data has " + data.featureCount() + " features but the network takes " + inputs);
        }
        if(data.classCount() != outputs){
            throw new IllegalArgumentException("the data has " + data.classCount() + " classes but the network has " + outputs + " outputs");
        }
    }

    private static void printEpoch(int epoch, int epochs, double rate, double loss, double accuracy, double validationLoss, double validationAccuracy, double seconds){
        StringBuilder sb = new StringBuilder();
        sb.append(String.format(Locale.US, "epoch %3d/%d", epoch, epochs));

        if(!Double.isNaN(rate)){
            sb.append(String.format(Locale.US, "  lr %.2e", rate));
        }
        sb.append(String.format(Locale.US, "  train loss %.4f acc %6.2f%%", loss, 100 * accuracy));
        if(!Double.isNaN(validationLoss)){
            sb.append(String.format(Locale.US, "  |  val loss %.4f acc %6.2f%%", validationLoss, 100 * validationAccuracy));
        }
        sb.append(String.format(Locale.US, "  |  %.1fs", seconds));
        System.out.println(sb);
    }
}
