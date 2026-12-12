package neuralforge.gui;

import neuralforge.training.TrainingHistory;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import static neuralforge.TestHelper.*;

public class CurveViewTest{

    public static void main(String[] args) throws IOException{
        System.setProperty("java.awt.headless", "true");

        testSummary();
        testDuration();
        testLoadFile();
        testButtons();
        testBadFile();
        testAppHelper();
        finish();
    }

    private static TrainingHistory history(){
        TrainingHistory history = new TrainingHistory(3);
        history.record(0.9, 0.70, 0.80, 0.72, 30.0, 0.1);
        history.record(0.5, 0.85, 0.60, 0.83, 31.0, 0.05);
        history.record(0.3, 0.91, 0.45, 0.80, 29.0, 0.025);
        return history;
    }

    private static Path write(String text) throws IOException{
        Path file = Files.createTempFile("curve", ".csv");
        Files.write(file, text.getBytes(StandardCharsets.UTF_8));
        file.toFile().deleteOnExit();
        return file;
    }

    private static void testSummary(){
        String[] lines = CurveView.summarize(history());
        check("three lines", lines.length == 3);
        check("epochs and time", lines[0].equals("3 epochs, trained for 1 min 30 s"));
        check("best and last accuracy", lines[1].equals("validation accuracy: last 80.00%, best 83.00% at epoch 2"));
        check("final losses", lines[2].equals("loss at the last epoch: training 0.3000, validation 0.4500"));

        TrainingHistory plain = new TrainingHistory(1);
        plain.record(0.4, 0.9, Double.NaN, Double.NaN, Double.NaN);
        String[] plainLines = CurveView.summarize(plain);
        check("one epoch is singular and has no time", plainLines[0].equals("1 epoch"));
        check("no validation data is said", plainLines[1].contains("no validation data"));
        check("only the training loss", plainLines[2].equals("loss at the last epoch: training 0.4000"));

        TrainingHistory gap = new TrainingHistory(3);
        gap.record(0.5, 0.8, 0.6, 0.75, 1.0);
        gap.record(0.4, 0.85, 0.5, 0.80, 1.0);
        gap.record(0.3, 0.9, Double.NaN, Double.NaN, 1.0);
        check("the last validation accuracy that exists is used", CurveView.summarize(gap)[1].contains("last 80.00%"));
    }

    private static void testDuration(){
        check("seconds", CurveView.duration(5.0).equals("5.0 s"));
        check("minutes", CurveView.duration(75.0).equals("1 min 15 s"));
        check("one hour and more", CurveView.duration(3725.0).equals("1 h 02 min"));
        check("just under a minute", CurveView.duration(59.0).equals("59.0 s"));
    }

    private static void testLoadFile() throws IOException{
        CurveView view = new CurveView();
        check("starts without a history", view.getChart().getHistory() == null);
        check("starts with a hint", view.getChart().getMessage().contains("Open history"));

        Path file = write("epoch,learning_rate,train_loss,train_accuracy,validation_loss,validation_accuracy,seconds\n"
            + "1,0.1,0.9,0.70,0.8,0.72,2.0\n"
            + "2,0.05,0.5,0.85,0.6,0.83,2.0\n");
        view.loadFile(file.toString());

        check("the history is shown", view.getChart().getHistory() != null && view.getChart().getHistory().epochCount() == 2);
        check("the file name is shown", view.getFileText().contains(file.getFileName().toString()));
        check("the numbers are shown", view.getSummaryText().contains("2 epochs") && view.getSummaryText().contains("<br>"));

        view.showNothing("empty now");
        check("showNothing removes the history", view.getChart().getHistory() == null && view.getChart().getMessage().equals("empty now"));
        check("showNothing clears the file name", view.getFileText().equals("no history loaded"));
    }

    private static void testButtons() throws IOException{
        CurveView view = new CurveView();
        check("loss is pressed at the start", view.getMetricButton(TrainingCurvePanel.Metric.LOSS).isSelected());

        view.getMetricButton(TrainingCurvePanel.Metric.ACCURACY).doClick();
        check("the accuracy button switches the chart", view.getChart().getMetric() == TrainingCurvePanel.Metric.ACCURACY);
        check("only one button is pressed", !view.getMetricButton(TrainingCurvePanel.Metric.LOSS).isSelected());

        view.getMetricButton(TrainingCurvePanel.Metric.LEARNING_RATE).doClick();
        check("the learning rate button switches the chart", view.getChart().getMetric() == TrainingCurvePanel.Metric.LEARNING_RATE);

        GuiTestHelper.paint(view, 700, 520);
        view.showHistory(history(), "test");
        GuiTestHelper.paint(view, 700, 520);
    }

    private static void testBadFile() throws IOException{
        CurveView view = new CurveView();
        view.showHistory(history(), "good.csv");

        Path bad = write("a,b\n1,2\n");
        expectThrows("a file that is no history", () -> view.loadFile(bad.toString()));
        check("the old history stays after a failed load", view.getChart().getHistory() != null && view.getFileText().contains("good.csv"));
        expectThrows("a missing file", () -> view.loadFile("no/such/file.csv"));
    }

    private static void testAppHelper() throws IOException{
        CurveView view = new CurveView();

        DigitApp.showHistory(view, null);
        check("no path: the page says where to look", view.getChart().getHistory() == null && view.getChart().getMessage().contains("results folder"));

        Path bad = write("a,b\n1,2\n");
        DigitApp.showHistory(view, bad.toString());
        check("a bad file does not stop the window", view.getChart().getHistory() == null && view.getChart().getMessage().contains("Could not read"));

        Path good = write("epoch,train_loss,train_accuracy\n1,0.5,0.8\n2,0.4,0.9\n");
        DigitApp.showHistory(view, good.toString());
        check("a good file is shown", view.getChart().getHistory() != null && view.getChart().getHistory().epochCount() == 2);
    }
}
