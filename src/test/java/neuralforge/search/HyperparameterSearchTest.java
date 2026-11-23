package neuralforge.search;

import neuralforge.TestCsv;
import neuralforge.cli.ConfigException;
import neuralforge.cli.RunConfig;
import neuralforge.data.CsvReader;
import neuralforge.data.CsvTable;
import neuralforge.data.DataReport;
import neuralforge.data.LabeledRows;
import neuralforge.io.ModelBundle;
import java.io.PrintStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import static neuralforge.TestHelper.*;

public class HyperparameterSearchTest{

    private static Path dir;
    private static String csv;

    public static void main(String[] args){
        dir = TestCsv.tempDir();
        csv = TestCsv.write(dir, "data.csv", TestCsv.learnable(240, 5));

        testGridSearch();
        testScoresAreWhatTheyClaim();
        testRankingAndRefit();
        testTestRowsAreKeptAside();
        testFiles();
        testInvalidCandidates();
        testNoValidCandidate();
        testRandomSearch();
        testMetrics();
        testTiesGoToTheEarlierCandidate();
        testNoRefit();
        testProgressOfTheFinalTraining();
        testSmallClassWarning();
        testCandidatesList();
        finish();
    }

    private static SearchConfig search(String model, String search, String space){
        return SearchConfig.fromText("[data]\nfile = " + csv + "\ntarget = label\ntest_fraction = 0.25\n"
            + "[model]\nhidden = 8\n"
            + "[train]\nepochs = 40\nbatch_size = 16\nlearning_rate = 0.01\nprint_every = 0\n"
            + "[output]\nmodel = " + dir.resolve(model) + "\n"
            + "[search]\n" + search + "\n[space]\n" + space + "\n", "test.cfg");
    }

    private static HyperparameterSearch.Result run(SearchConfig config, TestCsv.Capture capture){
        return HyperparameterSearch.run(config, capture.stream());
    }

    private static HyperparameterSearch.Result run(SearchConfig config){
        return run(config, new TestCsv.Capture());
    }

    private static final String GRID = "mode = grid\nfolds = 3\nseed = 3";
    private static final String SPACE = "train.learning_rate = grid 0.001 | 0.03\nmodel.hidden = grid 4 | 12";

    private static void testGridSearch(){
        TestCsv.Capture capture = new TestCsv.Capture();
        HyperparameterSearch.Result r = run(search("g.nfm", GRID, SPACE), capture);
        String text = capture.text();

        check("2 x 2 candidates", r.getAll().size() == 4 && r.getRanked().size() == 4 && r.getInvalid().isEmpty());
        check("every candidate has a summary with 3 folds", r.getAll().get(0).getSummary().getFolds().size() == 3 && r.getFoldCount() == 3);
        check("the candidates are numbered from 1 in the order of the grid", r.getAll().get(0).getIndex() == 1 && r.getAll().get(3).getIndex() == 4);
        check("the first candidate is the first of the grid", r.getAll().get(0).getParams().toString().equals("{train.learning_rate=0.001, model.hidden=4}"));

        check("the output announces the search", text.contains("grid search: 4 candidates x 3 folds = 12 trainings, scored by accuracy"));
        check("a progress line per candidate", text.contains("[1/4]") && text.contains("[4/4]") && text.contains("+-"));
        check("the table of the best candidates", text.contains("top 4 of 4 candidates") && text.contains("macro_f1"));
        check("the final test is announced", text.contains("best candidate #") && text.contains("testing it once"));
        check("the result of the test is printed", text.contains("test accuracy") && text.contains("cross-validation said"));
    }

    private static void testScoresAreWhatTheyClaim(){
        SearchConfig config = search("h.nfm", GRID, SPACE);
        HyperparameterSearch.Result r = run(config);

        RunConfig base = config.getBaseRun();
        CsvTable table = CsvReader.readAuto(csv, true);
        LabeledRows labeled = LabeledRows.of(table, table.columnIndex("label"), base.toDataOptions(), new DataReport());
        int[] trainRows = labeled.split(base.getTestFraction(), base.getDataSeed())[0];
        List<CrossValidator.Fold> folds = CrossValidator.prepareFolds(labeled, trainRows, 3, 3);

        HyperparameterSearch.Candidate first = r.getAll().get(0);
        CrossValidator.Summary byHand = CrossValidator.evaluate(folds, config.candidateConfig(first.getParams()));
        check("the accuracy of candidate 1 is reproduced exactly", byHand.mean(Metric.ACCURACY) == first.getSummary().mean(Metric.ACCURACY));
        check("and its loss", byHand.mean(Metric.LOSS) == first.getSummary().mean(Metric.LOSS));
        check("and its spread", byHand.std(Metric.MACRO_F1) == first.getSummary().std(Metric.MACRO_F1));
    }

    private static void testRankingAndRefit(){
        HyperparameterSearch.Result r = run(search("r.nfm", GRID, SPACE));
        List<HyperparameterSearch.Candidate> ranked = r.getRanked();

        boolean sorted = true;
        for(int i = 1; i < ranked.size(); i++){
            sorted &= ranked.get(i - 1).getSummary().mean(Metric.ACCURACY) >= ranked.get(i).getSummary().mean(Metric.ACCURACY);
        }
        check("ranked by the mean accuracy, best first", sorted);
        check("the ranks are 1, 2, 3, 4", ranked.get(0).getRank() == 1 && ranked.get(3).getRank() == 4);
        check("the best is the first of the ranking", r.getBest() == ranked.get(0));

        check("the best candidate was refit and tested", r.wasRefit() && !Double.isNaN(r.getTestAccuracy()));
        check("the test accuracy is good, " + r.getTestAccuracy(), r.getTestAccuracy() > 0.85);
        check("macro f1, loss and baseline are set", r.getTestMacroF1() > 0 && r.getTestLoss() > 0 && r.getBaselineAccuracy() > 0.4);
        check("the sizes of the parts", r.getTrainRows() + r.getTestRows() == 240 && r.getTestRows() >= 55 && r.getTestRows() <= 65);
    }

    private static void testTestRowsAreKeptAside(){
        SearchConfig config = search("t.nfm", GRID, SPACE);
        HyperparameterSearch.Result r = run(config);

        CsvTable table = CsvReader.readAuto(csv, true);
        LabeledRows labeled = LabeledRows.of(table, table.columnIndex("label"), config.getBaseRun().toDataOptions(), new DataReport());
        int[][] split = labeled.split(0.25, 42);
        check("the same split as a normal run", r.getTestRows() == split[1].length && r.getTrainRows() == split[0].length);

        ModelBundle bundle = ModelBundle.load(r.getModelPath());
        check("the model was saved with its preprocessor", bundle.getClassNames().length == 2 && bundle.getNotes().get("search").contains("grid, 4 candidates, 3 folds"));
        check("the notes say which settings won", bundle.getNotes().get("best_settings").equals(r.getBest().describe()));
        check("the notes carry the cross-validation score", bundle.getNotes().get("cv_score").contains("+-"));
    }

    private static void testFiles(){
        String report = dir.resolve("out/report.csv").toString();
        String bestConfig = dir.resolve("out/best.cfg").toString();
        HyperparameterSearch.Result r = run(search("f.nfm", GRID + "\nreport = " + report + "\nbest_config = " + bestConfig, SPACE));

        check("the paths are in the result", r.getReportPath().equals(report) && r.getBestConfigPath().equals(bestConfig) && r.getModelPath().endsWith("f.nfm"));
        check("model files", Files.exists(Paths.get(r.getModelPath())) && Files.exists(Paths.get(ModelBundle.preprocessorPath(r.getModelPath()))));

        String[] lines = TestCsv.read(report).trim().split("\n");
        check("the report has a header and a line per candidate", lines.length == 5);
        check("the header, got " + lines[0], lines[0].startsWith("rank,candidate,train.learning_rate,model.hidden,accuracy_mean,accuracy_std,macro_f1_mean"));
        check("the first line is the best candidate", lines[1].startsWith("1," + r.getBest().getIndex() + ","));
        check("the report holds numbers with a decimal point", lines[1].matches(".*,0\\.\\d{6},0\\.\\d{6},.*"));

        RunConfig best = RunConfig.fromFile(bestConfig, new ArrayList<String>());
        Map<String, String> params = r.getBest().getParams();
        check("the best config has the winning learning rate", best.effectiveLearningRate() == Double.parseDouble(params.get("train.learning_rate")));
        check("and the winning layers", best.getHidden().toString().equals("[" + params.get("model.hidden") + "]"));
        check("and the rest of the base run", best.getEpochs() == 40 && best.getDataFile().equals(csv));
        String text = TestCsv.read(bestConfig);
        check("it has no search sections", !text.contains("[search]") && !text.contains("[space]"));
        check("it says where it comes from", text.startsWith("# The best candidate of a hyperparameter search"));
    }

    private static void testInvalidCandidates(){
        String report = dir.resolve("inv/report.csv").toString();
        SearchConfig config = SearchConfig.fromText("[data]\nfile = " + csv + "\ntarget = label\n[model]\nhidden = none\n[train]\nepochs = 20\nlearning_rate = 0.05\nprint_every = 0\n"
            + "[output]\nmodel = " + dir.resolve("inv.nfm") + "\n[search]\nmode = grid\nfolds = 3\nreport = " + report + "\n[space]\nmodel.dropout = grid 0 | 0.3 | 0.5\n", "inv.cfg");
        TestCsv.Capture capture = new TestCsv.Capture();
        HyperparameterSearch.Result r = run(config, capture);

        check("one valid candidate, two skipped", r.getRanked().size() == 1 && r.getInvalid().size() == 2 && r.getAll().size() == 3);
        HyperparameterSearch.Candidate skipped = r.getInvalid().get(0);
        check("a skipped candidate has an error and no summary", skipped.getError().contains("needs at least one hidden layer") && skipped.getSummary() == null
            && !skipped.isValid() && skipped.getRank() == 0);
        check("the output says so", capture.text().contains("skipped: ") && capture.text().contains("2 candidate(s) were skipped"));
        check("the best is the valid one", r.getBest().getParams().get("model.dropout").equals("0"));

        String[] lines = TestCsv.read(report).trim().split("\n");
        check("the report lists skipped candidates after the ranked ones, with the error", lines.length == 4 && lines[1].startsWith("1,1,") && lines[2].startsWith(",2,")
            && lines[2].contains("needs at least one hidden layer"));
    }

    private static void testNoValidCandidate(){
        SearchConfig config = SearchConfig.fromText("[data]\nfile = " + csv + "\ntarget = label\n[model]\nhidden = none\n[train]\nepochs = 5\nprint_every = 0\n"
            + "[output]\nmodel = " + dir.resolve("none.nfm") + "\n[search]\nmode = grid\nfolds = 3\n[space]\nmodel.dropout = grid 0.3 | 0.5\n", "none.cfg");
        String message = null;
        try{
            run(config);
        }catch(ConfigException e){
            message = e.getMessage();
        }
        check("nothing valid, got " + message, message != null && message.contains("none of the 2 candidates was valid") && message.contains("needs at least one hidden layer"));
        check("no model was saved", !Files.exists(dir.resolve("none.nfm")));
    }

    private static void testRandomSearch(){
        String space = "train.learning_rate = log 0.0005 0.05\nmodel.dropout = uniform 0 0.3\nmodel.hidden = grid 4 | 12";
        HyperparameterSearch.Result a = run(search("ra.nfm", "mode = random\ntrials = 6\nfolds = 3\nseed = 11", space));
        HyperparameterSearch.Result b = run(search("rb.nfm", "mode = random\ntrials = 6\nfolds = 3\nseed = 11", space));
        HyperparameterSearch.Result c = run(search("rc.nfm", "mode = random\ntrials = 6\nfolds = 3\nseed = 12", space));

        check("6 candidates", a.getAll().size() == 6);
        check("the same seed gives the same candidates and scores", sameSearch(a, b));
        check("another seed gives other candidates", !a.getAll().get(0).getParams().equals(c.getAll().get(0).getParams()));

        boolean inside = true;
        for(HyperparameterSearch.Candidate candidate : a.getAll()){
            double rate = Double.parseDouble(candidate.getParams().get("train.learning_rate"));
            double drop = Double.parseDouble(candidate.getParams().get("model.dropout"));
            inside &= rate >= 0.0004999 && rate <= 0.05001 && drop >= 0 && drop <= 0.3;
        }
        check("the candidates are inside the space", inside);
    }

    private static boolean sameSearch(HyperparameterSearch.Result a, HyperparameterSearch.Result b){
        if(a.getAll().size() != b.getAll().size()){
            return false;
        }
        for(int i = 0; i < a.getAll().size(); i++){
            HyperparameterSearch.Candidate x = a.getAll().get(i);
            HyperparameterSearch.Candidate y = b.getAll().get(i);
            if(!x.getParams().equals(y.getParams()) || x.getSummary().mean(Metric.ACCURACY) != y.getSummary().mean(Metric.ACCURACY)){
                return false;
            }
        }
        return a.getBest().getIndex() == b.getBest().getIndex() && a.getTestAccuracy() == b.getTestAccuracy();
    }

    private static void testMetrics(){
        HyperparameterSearch.Result loss = run(search("l.nfm", "mode = grid\nfolds = 3\nmetric = loss\nrefit = false", SPACE));
        List<HyperparameterSearch.Candidate> ranked = loss.getRanked();
        boolean ascending = true;
        for(int i = 1; i < ranked.size(); i++){
            ascending &= ranked.get(i - 1).getSummary().mean(Metric.LOSS) <= ranked.get(i).getSummary().mean(Metric.LOSS);
        }
        check("the loss is minimized: the best has the lowest loss", ascending);

        HyperparameterSearch.Result f1 = run(search("f1.nfm", "mode = grid\nfolds = 3\nmetric = macro_f1\nrefit = false", SPACE));
        List<HyperparameterSearch.Candidate> byF1 = f1.getRanked();
        boolean descending = true;
        for(int i = 1; i < byF1.size(); i++){
            descending &= byF1.get(i - 1).getSummary().mean(Metric.MACRO_F1) >= byF1.get(i).getSummary().mean(Metric.MACRO_F1);
        }
        check("macro f1 is maximized", descending);
    }

    private static void testTiesGoToTheEarlierCandidate(){
        HyperparameterSearch.Result r = run(search("tie.nfm", "mode = grid\nfolds = 3\nrefit = false", "train.print_every = grid 0 | 5"));
        HyperparameterSearch.Candidate first = r.getAll().get(0);
        HyperparameterSearch.Candidate second = r.getAll().get(1);
        check("the two candidates have identical scores", first.getSummary().mean(Metric.ACCURACY) == second.getSummary().mean(Metric.ACCURACY)
            && first.getSummary().std(Metric.ACCURACY) == second.getSummary().std(Metric.ACCURACY));
        check("the earlier one ranks first", first.getRank() == 1 && second.getRank() == 2 && r.getBest() == first);
    }

    private static void testNoRefit(){
        HyperparameterSearch.Result r = run(search("norefit.nfm", "mode = grid\nfolds = 3\nrefit = false", SPACE));
        check("not refit", !r.wasRefit() && r.getModelPath() == null);
        check("no test result", Double.isNaN(r.getTestAccuracy()) && Double.isNaN(r.getTestLoss()));
        check("no model file", !Files.exists(dir.resolve("norefit.nfm")));
        check("the ranking is still there", r.getRanked().size() == 4 && r.getBest().getRank() == 1);
    }

    private static void testProgressOfTheFinalTraining(){
        PrintStream before = System.out;
        TestCsv.Capture quiet = new TestCsv.Capture();
        run(search("quiet.nfm", GRID, SPACE), quiet);
        check("with print_every = 0 there are no epoch lines", !quiet.text().contains("epoch  "));

        SearchConfig loud = SearchConfig.fromText("[data]\nfile = " + csv + "\ntarget = label\n[model]\nhidden = 8\n[train]\nepochs = 20\nprint_every = 10\n"
            + "[output]\nmodel = " + dir.resolve("loud.nfm") + "\n[search]\nmode = grid\nfolds = 3\n[space]\ntrain.learning_rate = grid 0.01 | 0.03\n", "loud.cfg");
        TestCsv.Capture capture = new TestCsv.Capture();
        run(loud, capture);
        check("with print_every = 10 the final training shows epoch lines, got\n" + capture.text(), capture.text().contains("epoch  10/20") && capture.text().contains("epoch  20/20"));
        check("the folds are silent: only the final training prints epochs", capture.text().split("epoch  10/20").length == 2);
        check("System.out is back", System.out == before);
    }

    private static void testSmallClassWarning(){
        StringBuilder sb = new StringBuilder("x,label\n");
        for(int i = 0; i < 60; i++){
            sb.append(i).append(",").append(i < 3 ? "rare" : (i % 2 == 0 ? "a" : "b")).append("\n");
        }
        String file = TestCsv.write(dir, "rare.csv", sb.toString());
        SearchConfig config = SearchConfig.fromText("[data]\nfile = " + file + "\ntarget = label\n[model]\nhidden = 4\n[train]\nepochs = 5\nprint_every = 0\n"
            + "[output]\nmodel = " + dir.resolve("rare.nfm") + "\n[search]\nmode = grid\nfolds = 5\nrefit = false\n[space]\ntrain.batch_size = grid 8 | 16\n", "rare.cfg");
        TestCsv.Capture capture = new TestCsv.Capture();
        run(config, capture);
        check("a class with fewer rows than folds is warned about, got\n" + capture.text(), capture.text().contains("warning: class 'rare' has only")
            && capture.text().contains("fewer than the 5 folds"));
    }

    private static void testCandidatesList(){
        SearchConfig grid = search("c.nfm", GRID, SPACE);
        check("a grid lists all its combinations", HyperparameterSearch.candidates(grid).size() == 4);
        SearchConfig random = search("c.nfm", "mode = random\ntrials = 9\nfolds = 3", "train.learning_rate = log 0.001 0.1");
        check("random search lists its trials", HyperparameterSearch.candidates(random).size() == 9);
        check("describe joins the settings with semicolons", HyperparameterSearch.describe(grid.getSpace().grid().get(1)).equals("train.learning_rate=0.001; model.hidden=12"));
        check("a comma in a value stays unambiguous", HyperparameterSearch.describe(search("c.nfm", GRID, "model.hidden = grid 32, 16").getSpace().grid().get(0)).equals("model.hidden=32, 16"));
        check("formatRanking says how many are shown", HyperparameterSearch.formatRanking(run(search("fr.nfm", "mode = grid\nfolds = 3\nrefit = false", SPACE)), 2).contains("top 2 of 4 candidates"));
    }
}
