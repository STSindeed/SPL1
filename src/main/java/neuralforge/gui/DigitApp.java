package neuralforge.gui;

import neuralforge.io.ModelIO;
import neuralforge.network.NeuralNetwork;
import javax.swing.JFrame;
import javax.swing.JTabbedPane;
import javax.swing.SwingUtilities;
import javax.swing.UIManager;
import java.awt.GraphicsEnvironment;

public class DigitApp{

    private DigitApp(){
    }

    public static void main(String[] args){
        String modelPath = args.length > 0 ? args[0] : "models/mnist.nfm";
        if(args.length > 1){
            launch(modelPath, args[1]);
        }else{
            launch(modelPath);
        }
    }

    public static void launch(String modelPath){
        launch(modelPath, HistoryFinder.find(modelPath));
    }

    public static void launch(String modelPath, String historyPath){
        if(GraphicsEnvironment.isHeadless()){
            System.out.println("this computer has no display, the window cannot be opened");
            return;
        }

        NeuralNetwork network = ModelIO.load(modelPath);
        DigitClassifier classifier = new DigitClassifier(network);
        String info = "model " + modelPath + "  (" + classifier.describe() + ")";

        SwingUtilities.invokeLater(() -> {
            useSystemLook();

            DigitPanel digits = new DigitPanel(classifier, info);
            CurveView curves = new CurveView();
            showHistory(curves, historyPath);

            JTabbedPane tabs = new JTabbedPane();
            tabs.addTab("Recognize", digits);
            tabs.addTab("Training curve", curves);

            JFrame frame = new JFrame("NeuralForge digit recognizer");
            frame.setDefaultCloseOperation(JFrame.EXIT_ON_CLOSE);
            frame.setContentPane(tabs);
            frame.pack();

            frame.setMinimumSize(frame.getSize());
            frame.setLocationRelativeTo(null);
            frame.setVisible(true);
        });
    }

    static void showHistory(CurveView curves, String historyPath){
        if(historyPath == null){
            curves.showNothing("No training history found in the results folder. Train a model with: run mnist-tuned, "
                + "or press \"Open history...\" to choose a file.");
            return;
        }
        try{
            curves.loadFile(historyPath);
        }catch(RuntimeException e){
            curves.showNothing("Could not read the history " + historyPath + ": " + e.getMessage());
        }
    }

    private static void useSystemLook(){
        try{
            UIManager.setLookAndFeel(UIManager.getSystemLookAndFeelClassName());
        }catch(Exception e){
        }
    }
}
