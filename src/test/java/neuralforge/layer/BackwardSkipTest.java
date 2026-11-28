package neuralforge.layer;

import neuralforge.activation.ReLU;
import neuralforge.activation.Softmax;
import neuralforge.gradcheck.GradientChecker;
import neuralforge.init.HeInitializer;
import neuralforge.init.XavierInitializer;
import neuralforge.loss.CrossEntropy;
import neuralforge.math.Matrix;
import neuralforge.network.NeuralNetwork;
import java.util.Random;
import static neuralforge.TestHelper.*;

public class BackwardSkipTest{

    public static void main(String[] args){
        testLayer();
        testNetworkGradients();
        testGradientCheckStillPasses();
        finish();
    }

    private static DenseLayer layer(long seed){
        return new DenseLayer(6, 4, new ReLU(), new HeInitializer(), new Random(seed));
    }

    private static void testLayer(){
        Matrix x = Matrix.randomUniform(5, 6, -1, 1, new Random(1));
        Matrix g = Matrix.randomUniform(5, 4, -1, 1, new Random(2));

        DenseLayer full = layer(3);
        full.forward(x);
        Matrix gradInput = full.backward(g, true);

        DenseLayer skipping = layer(3);
        skipping.forward(x);
        Matrix nothing = skipping.backward(g, false);

        check("with the flag off nothing is returned", nothing == null);
        check("with the flag on the gradient for the input is returned", gradInput != null && gradInput.rows() == 5 && gradInput.cols() == 6);
        check("the weight gradient is the same", skipping.getGradWeights().approxEquals(full.getGradWeights(), 0.0));
        check("the bias gradient is the same", skipping.getGradBiases().approxEquals(full.getGradBiases(), 0.0));

        DenseLayer plain = layer(3);
        plain.forward(x);
        Matrix viaShortForm = plain.backward(g);
        check("the one-argument form still returns the gradient", viaShortForm.approxEquals(gradInput, 0.0));

        expectThrows("still checks the shape of the gradient", () -> layer(3).backward(g, false));
    }

    private static NeuralNetwork network(long seed){
        Random rng = new Random(seed);
        NeuralNetwork net = new NeuralNetwork();
        net.addLayer(new DenseLayer(6, 8, new ReLU(), new HeInitializer(), rng));
        net.addLayer(new DenseLayer(8, 5, new ReLU(), new HeInitializer(), rng));
        net.addLayer(new DenseLayer(5, 3, new Softmax(), new XavierInitializer(), rng));
        return net;
    }

    private static void testNetworkGradients(){
        Matrix x = Matrix.randomUniform(7, 6, -1, 1, new Random(4));
        Matrix y = Matrix.zeros(7, 3);
        for(int i = 0; i < 7; i++){
            y.set(i, i % 3, 1.0);
        }

        NeuralNetwork net = network(5);
        net.computeGradients(x, y, new CrossEntropy());

        NeuralNetwork manual = network(5);
        Matrix predicted = manual.forward(x);
        Matrix gradient = new CrossEntropy().gradient(predicted, y);
        for(int i = manual.getLayers().size() - 1; i >= 0; i--){
            gradient = manual.getLayers().get(i).backward(gradient);
        }

        boolean same = true;
        for(int i = 0; i < 3; i++){
            same &= net.getLayers().get(i).getGradWeights().approxEquals(manual.getLayers().get(i).getGradWeights(), 0.0);
            same &= net.getLayers().get(i).getGradBiases().approxEquals(manual.getLayers().get(i).getGradBiases(), 0.0);
        }
        check("all gradients of the network are exactly those of the complete backward pass", same);
    }

    private static void testGradientCheckStillPasses(){
        Matrix x = Matrix.randomUniform(6, 6, -1, 1, new Random(6));
        Matrix y = Matrix.zeros(6, 3);
        for(int i = 0; i < 6; i++){
            y.set(i, i % 3, 1.0);
        }
        double error = GradientChecker.check(network(7), new CrossEntropy(), x, y, false);
        check("numerical and analytical gradients still agree, error " + error, error < 1e-6);
    }
}
