package neuralforge.cli;

import neuralforge.TestCsv;
import neuralforge.data.CsvReader;
import neuralforge.data.CsvTable;
import neuralforge.data.DataFormatException;
import neuralforge.data.DataReport;
import neuralforge.data.TableProfiler;
import neuralforge.io.ModelBundle;
import neuralforge.math.Matrix;
import java.io.IOException;
import java.io.StringWriter;
import java.nio.file.Path;
import java.util.Arrays;
import static neuralforge.TestHelper.*;

public class PredictorTest{

    private static ModelBundle bundle;

    public static void main(String[] args){
        Path dir = TestCsv.tempDir();
        String csv = TestCsv.write(dir, "train.csv", TestCsv.learnable(300, 1));
        RunConfig config = RunConfig.fromText("[data]\nfile = " + csv + "\ntarget = label\ntest_fraction = 0.25\n[model]\nhidden = 12\n"
            + "[train]\nepochs = 120\nbatch_size = 16\nlearning_rate = 0.01\nprint_every = 0\n[output]\nmodel = " + dir.resolve("m.nfm") + "\n", "test");
        TestCsv.Capture quiet = new TestCsv.Capture();
        TrainingRun.run(config, quiet.stream());
        bundle = ModelBundle.load(dir.resolve("m.nfm").toString());

        testPredictionResult();
        testPredict();
        testChunks();
        testNewData();
        testWriteCsv();
        testNameClash();
        testQuotingAndDelimiter();
        testEvaluator();
        testEvaluatorSkippedRows();
        testEvaluatorErrors();
        finish();
    }

    private static CsvTable table(String csv){
        return CsvReader.read(TestCsv.write(TestCsv.tempDir(), "t.csv", csv), true);
    }

    private static String messageOf(Runnable code){
        try{
            code.run();
        }catch(DataFormatException e){
            return e.getMessage();
        }catch(RuntimeException e){
            return "wrong exception type " + e.getClass().getName() + ": " + e.getMessage();
        }
        return null;
    }

    private static void testPredictionResult(){
        Matrix p = new Matrix(new double[][]{{0.9, 0.1}, {0.2, 0.8}, {0.6, 0.4}});
        PredictionResult r = new PredictionResult(new int[]{0, 1, 0}, p, new String[]{"no", "yes"});
        check("size", r.size() == 3);
        check("class and name", r.classOf(1) == 1 && r.className(1).equals("yes") && r.className(0).equals("no"));
        check("confidence is the probability of the chosen class", r.confidence(1) == 0.8 && r.confidence(2) == 0.6);
        check("probability of any class", r.probability(0, 1) == 0.1);
        check("counts", Arrays.equals(r.classCounts(), new int[]{2, 1}));

        PredictionResult picked = r.select(new int[]{2, 1});
        check("select keeps the order", picked.size() == 2 && picked.className(0).equals("no") && picked.confidence(1) == 0.8);
        expectThrows("select nothing", () -> r.select(new int[0]));
        expectThrows("sizes that do not fit", () -> new PredictionResult(new int[]{0}, p, new String[]{"no", "yes"}));
    }

    private static void testPredict(){
        CsvTable t = table(TestCsv.learnable(40, 7));
        DataReport report = new DataReport();
        PredictionResult r = new Predictor(bundle).predict(t, null, report);

        check("one answer per row", r.size() == 40);
        boolean sums = true;
        boolean argmax = true;
        for(int i = 0; i < r.size(); i++){
            double sum = 0.0;
            double best = -1.0;
            int bestClass = -1;
            for(int c = 0; c < 2; c++){
                sum += r.probability(i, c);
                if(r.probability(i, c) > best){
                    best = r.probability(i, c);
                    bestClass = c;
                }
            }
            sums &= Math.abs(sum - 1.0) < 1e-9;
            argmax &= r.classOf(i) == bestClass && r.confidence(i) == best;
        }
        check("probabilities add up to 1", sums);
        check("the class is the most probable one", argmax);

        PredictionResult some = new Predictor(bundle).predict(t, new int[]{5, 17, 33}, new DataReport());
        check("a subset gives the same answers", some.size() == 3 && some.classOf(0) == r.classOf(5) && some.classOf(1) == r.classOf(17)
            && some.probability(2, 0) == r.probability(33, 0));

        check("the order of the rows is kept", new Predictor(bundle).predict(t, new int[]{33, 5}, new DataReport()).confidence(0) == r.confidence(33));
        expectThrows("no rows", () -> new Predictor(bundle).predict(t, new int[0], new DataReport()));
    }

    private static void testChunks(){
        CsvTable big = table(TestCsv.learnable(2500, 9));
        PredictionResult all = new Predictor(bundle).predict(big, null, new DataReport());
        check("all rows answered", all.size() == 2500);

        boolean same = true;
        for(int row : new int[]{0, 998, 999, 1000, 1001, 1999, 2000, 2499}){
            PredictionResult single = new Predictor(bundle).predict(big, new int[]{row}, new DataReport());
            same &= single.classOf(0) == all.classOf(row) && Math.abs(single.confidence(0) - all.confidence(row)) < 1e-12;
        }
        check("rows near the cuts get the same answers as when predicted alone", same);
    }

    private static void testNewData(){

        CsvTable t = table("note,color,x\nhello,purple,1.5\nworld,red,\n");
        DataReport report = new DataReport();
        PredictionResult r = new Predictor(bundle).predict(t, null, report);
        check("columns are found by name", r.size() == 2);
        check("a new category is reported, got " + report.getMessages(), report.warningCount() == 1 && report.getMessages().toString().contains("'purple'"));

        CsvTable noX = table("color\nred\n");
        String message = messageOf(() -> new Predictor(bundle).predict(noX, null, new DataReport()));
        check("a missing column is named, got " + message, message != null && message.contains("no column named 'x'") && message.contains("[color]"));

        CsvTable badNumber = table("x,color\n1.5,red\nabc,blue\n");
        String bad = messageOf(() -> new Predictor(bundle).predict(badNumber, null, new DataReport()));
        check("a bad number names the line, got " + bad, bad != null && bad.contains("line 3, column 'x'") && bad.contains("'abc'"));
    }

    private static String written(CsvTable t, int[] rows, PredictionResult r, boolean probabilities, char delimiter){
        try{
            StringWriter writer = new StringWriter();
            new Predictor(bundle).writeCsv(t, rows, r, probabilities, delimiter, writer);
            return writer.toString();
        }catch(IOException e){
            throw new RuntimeException(e);
        }
    }

    private static void testWriteCsv(){
        CsvTable t = table("x,color,id\n1.5,red,1\n-2,blue,2\n,green,3\n");
        PredictionResult r = new Predictor(bundle).predict(t, null, new DataReport());
        String text = written(t, TableProfiler.allRows(3), r, true, ',');
        String[] lines = text.split("\n");

        check("header and one line per row", lines.length == 4);
        check("header has the new columns at the end, got " + lines[0], lines[0].equals("x,color,id,predicted_label,confidence,prob_neg,prob_pos"));
        check("original cells are kept", lines[1].startsWith("1.5,red,1,") && lines[3].startsWith(",green,3,"));

        CsvTable back = CsvReader.read(TestCsv.write(TestCsv.tempDir(), "o.csv", text), true);
        boolean answers = back.columnCount() == 7;
        for(int i = 0; i < 3; i++){
            answers &= back.get(i, 3).equals(r.className(i));
            answers &= Math.abs(Double.parseDouble(back.get(i, 4)) - r.confidence(i)) < 1e-6;
            answers &= Math.abs(Double.parseDouble(back.get(i, 5)) + Double.parseDouble(back.get(i, 6)) - 1.0) < 1e-5;
        }
        check("answers read back from the written file", answers);

        String plain = written(t, TableProfiler.allRows(3), r, false, ',');
        check("without probabilities, got " + plain.split("\n")[0], plain.split("\n")[0].equals("x,color,id,predicted_label,confidence"));

        check("a decimal point even in other locales", !text.contains("0,9") && text.split("\n")[1].split(",").length == 7);
        expectThrows("rows and answers that do not match", () -> written(t, new int[]{0}, r, true, ','));
    }

    private static void testNameClash(){
        CsvTable t = table("x,color,predicted_label,confidence\n1.5,red,old,old\n");
        PredictionResult r = new Predictor(bundle).predict(t, null, new DataReport());
        String header = written(t, new int[]{0}, r, true, ',').split("\n")[0];
        check("new names get a number, got " + header, header.equals("x,color,predicted_label,confidence,predicted_label_2,confidence_2,prob_neg,prob_pos"));
    }

    private static void testQuotingAndDelimiter(){
        CsvTable t = table("x,color,note\n1.5,red,\"hello, world\"\n2,blue,\"say \"\"hi\"\"\"\n");
        PredictionResult r = new Predictor(bundle).predict(t, null, new DataReport());
        String text = written(t, TableProfiler.allRows(2), r, false, ',');
        CsvTable back = CsvReader.read(TestCsv.write(TestCsv.tempDir(), "q.csv", text), true);
        check("cells with commas and quotes survive", back.get(0, 2).equals("hello, world") && back.get(1, 2).equals("say \"hi\""));

        String semicolons = written(t, TableProfiler.allRows(2), r, false, ';');
        check("semicolon as delimiter", semicolons.split("\n")[0].equals("x;color;note;predicted_label;confidence"));
        CsvTable semi = CsvReader.read(TestCsv.write(TestCsv.tempDir(), "s.csv", semicolons), true, ';');
        check("and it reads back", semi.get(0, 2).equals("hello, world") && semi.columnCount() == 5);
    }

    private static void testEvaluator(){
        CsvTable t = table(TestCsv.learnable(200, 11));
        DataReport report = new DataReport();
        Evaluator.Result result = Evaluator.evaluate(bundle, t, report);

        check("all rows used", result.getRowCount() == 200 && result.getUsedCount() == 200 && result.getMissingLabels() == 0 && result.getUnknownLabels() == 0);

        PredictionResult predictions = new Predictor(bundle).predict(t, null, new DataReport());
        int right = 0;
        for(int i = 0; i < 200; i++){
            if(predictions.className(i).equals(t.get(i, 3))){
                right++;
            }
        }
        check("accuracy matches the count by hand", near(result.getAccuracy(), right / 200.0, 1e-12));
        check("the model learned something, accuracy " + result.getAccuracy(), result.getAccuracy() > 0.85);
        check("the matrix counts every used row", result.getMatrix().total() == 200 && near(result.getMatrix().accuracy(), result.getAccuracy(), 1e-12));
        check("the loss is a positive number", result.getLoss() > 0.0 && !Double.isNaN(result.getLoss()) && result.getLoss() < 1.0);
        check("wrong count adds up", result.wrongCount() == 200 - right);

        int[] wrong = result.wrongTableRows();
        PredictionResult wrongAnswers = result.wrongPredictions();
        boolean aligned = wrong.length == wrongAnswers.size();
        for(int i = 0; i < wrong.length && aligned; i++){
            aligned &= !wrongAnswers.className(i).equals(t.get(wrong[i], 3));
            aligned &= wrongAnswers.className(i).equals(predictions.className(wrong[i]));
        }
        check("every listed row is really wrong, with its own answer", aligned);
        check("true labels are kept", result.getActual().length == 200);
    }

    private static void testEvaluatorSkippedRows(){
        CsvTable t = table("x,color,label\n1.5,red,pos\n-1,blue,\n2,green,POS\n0.5,red,maybe\n3,red,?\n-4,blue,  Neg \n");
        DataReport report = new DataReport();
        Evaluator.Result result = Evaluator.evaluate(bundle, t, report);

        check("counts", result.getRowCount() == 6 && result.getUsedCount() == 3 && result.getMissingLabels() == 2 && result.getUnknownLabels() == 1);
        check("example of an unknown label", "maybe".equals(result.getExampleUnknown()));
        check("labels are written like in training (case, spaces)", result.getMatrix().total() == 3);
        String messages = report.getMessages().toString();
        check("warnings, got " + messages, messages.contains("2 row(s) have no label") && messages.contains("1 row(s) have a label the model does not know")
            && messages.contains("'maybe'") && report.warningCount() == 2);
    }

    private static void testEvaluatorErrors(){
        CsvTable noTarget = table("x,color\n1,red\n");
        String message = messageOf(() -> Evaluator.evaluate(bundle, noTarget, new DataReport()));
        check("no target column, got " + message, message != null && message.contains("no column 'label'") && message.contains("true labels") && message.contains("[x, color]"));

        CsvTable unknownOnly = table("x,color,label\n1,red,maybe\n2,blue,perhaps\n");
        String none = messageOf(() -> Evaluator.evaluate(bundle, unknownOnly, new DataReport()));
        check("no known label, got " + none, none != null && none.contains("nothing to evaluate"));

        CsvTable noLabels = table("x,color,label\n1,red,\n2,blue,NA\n");
        check("only missing labels", messageOf(() -> Evaluator.evaluate(bundle, noLabels, new DataReport())) != null);
    }
}
