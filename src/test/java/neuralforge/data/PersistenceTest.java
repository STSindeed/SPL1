package neuralforge.data;

import neuralforge.TestData;
import neuralforge.math.Matrix;
import neuralforge.preprocess.Imputer;
import neuralforge.preprocess.OneHotEncoder;
import neuralforge.preprocess.StandardScaler;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import static neuralforge.TestHelper.*;

public class PersistenceTest{

    public static void main(String[] args){
        testEscape();
        testFields();
        testLineCursor();
        testCsvWriter();
        testCsvRoundTrip();
        testRestoreParts();
        testPreprocessorRoundTrip();
        testRoundTripWithOptions();
        testRoundTripWithoutNumericColumns();
        testRoundTripWithoutScaling();
        testRoundTripKeepsEveryDigit();
        testReadErrors();
        finish();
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

    private static void testEscape(){
        String[] texts = {"", "plain", "a\tb", "line\nbreak", "cr\rhere", "back\\slash", "\\t is not a tab", "tab at end\t", "mixed \\ \t \n \r end", "ünïcode ✓"};
        boolean ok = true;
        for(String text : texts){
            String escaped = RecordText.escape(text);
            ok &= RecordText.unescape(escaped).equals(text);
            ok &= escaped.indexOf('\t') < 0 && escaped.indexOf('\n') < 0 && escaped.indexOf('\r') < 0;
        }
        check("escape and unescape give the text back, and the text has no raw tab or line break", ok);
        check("tab is written as \\t", RecordText.escape("a\tb").equals("a\\tb"));
        check("backslash is doubled", RecordText.escape("a\\b").equals("a\\\\b"));
        expectThrows("lone backslash at the end", () -> RecordText.unescape("abc\\"));
        expectThrows("unknown escape", () -> RecordText.unescape("a\\qb"));
    }

    private static void testFields(){
        String line = RecordText.line("tag", "with\ttab", "", "last");
        String[] fields = RecordText.fields(line);
        check("four fields", fields.length == 4);
        check("tab inside a field survives", fields[1].equals("with\ttab"));
        check("empty field survives", fields[2].isEmpty());
        check("last field", fields[3].equals("last"));
        check("a line with one field", RecordText.fields("only").length == 1);
        check("empty line is one empty field", RecordText.fields("").length == 1);
        check("trailing tab gives a trailing empty field", RecordText.fields("a\t").length == 2);
    }

    private static void testLineCursor(){
        List<String> lines = new ArrayList<>();
        lines.add(RecordText.line("name", "value"));
        lines.add(RecordText.line("count", "7"));
        lines.add(RecordText.line("flag", "true"));
        lines.add(RecordText.line("pair", "a", "b"));
        LineCursor cursor = new LineCursor(lines, "f.nfp");

        check("text", cursor.nextText("name").equals("value"));
        check("int", cursor.nextInt("count", 0, 10) == 7);
        check("boolean", cursor.nextBoolean("flag"));
        check("more than one value", Arrays.equals(cursor.next("pair", 2), new String[]{"a", "b"}));
        check("end", !cursor.hasNext());

        String ended = messageOf(() -> cursor.nextText("more"));
        check("reading past the end, got " + ended, ended != null && ended.contains("ended too early") && ended.contains("'more'"));

        LineCursor wrong = new LineCursor(Arrays.asList("x\t1", "y\t2"), "f.nfp");
        wrong.nextText("x");
        String tag = messageOf(() -> wrong.nextText("z"));
        check("wrong tag names the line, got " + tag, tag != null && tag.contains("f.nfp, line 2") && tag.contains("expected 'z' but found 'y'"));

        String count = messageOf(() -> new LineCursor(Arrays.asList("p\ta\tb"), "f").next("p", 1));
        check("wrong number of values, got " + count, count != null && count.contains("should have 1 value(s) but has 2"));

        String notInt = messageOf(() -> new LineCursor(Arrays.asList("n\tabc"), "f").nextInt("n", 0, 5));
        check("not a whole number, got " + notInt, notInt != null && notInt.contains("whole number") && notInt.contains("line 1"));

        String range = messageOf(() -> new LineCursor(Arrays.asList("n\t99"), "f").nextInt("n", 0, 5));
        check("outside the range, got " + range, range != null && range.contains("between 0 and 5"));

        String bool = messageOf(() -> new LineCursor(Arrays.asList("b\tmaybe"), "f").nextBoolean("b"));
        check("not a boolean, got " + bool, bool != null && bool.contains("true or false"));

        LineCursor numbers = new LineCursor(new ArrayList<String>(), "f");
        check("a finite number is parsed", numbers.parseDouble("1.5e-3") == 0.0015);
        check("NaN is refused", messageOf(() -> numbers.parseDouble("NaN")) != null);
        check("infinity is refused", messageOf(() -> numbers.parseDouble("Infinity")) != null);
        check("text is refused", messageOf(() -> numbers.parseDouble("abc")) != null);

        String damaged = messageOf(() -> new LineCursor(Arrays.asList("a\\qb\tx"), "f").nextText("a"));
        check("damaged escape, got " + damaged, damaged != null && damaged.contains("damaged text"));
    }

    private static void testCsvWriter(){
        check("plain cell", CsvWriter.cell("abc", ',').equals("abc"));
        check("cell with the delimiter", CsvWriter.cell("a,b", ',').equals("\"a,b\""));
        check("another delimiter", CsvWriter.cell("a,b", ';').equals("a,b") && CsvWriter.cell("a;b", ';').equals("\"a;b\""));
        check("quote inside", CsvWriter.cell("say \"hi\"", ',').equals("\"say \"\"hi\"\"\""));
        check("leading space is kept by quoting", CsvWriter.cell(" x", ',').equals("\" x\""));
        check("trailing space is kept by quoting", CsvWriter.cell("x ", ',').equals("\"x \""));
        check("empty cell", CsvWriter.cell("", ',').isEmpty());
        check("row", CsvWriter.format(new String[]{"a", "b,c", ""}, ',').equals("a,\"b,c\","));
    }

    private static void testCsvRoundTrip(){
        String[] header = {"name", "note"};
        String[][] rows = {
            {"plain", "simple"},
            {"with,comma", "say \"quoted\""},
            {" leading", "trailing "},
            {"", "empty first"},
            {"semi;colon", "tab\there"}
        };
        for(char delimiter : new char[]{',', ';', '\t'}){
            StringBuilder sb = new StringBuilder(CsvWriter.format(header, delimiter)).append("\n");
            for(String[] row : rows){
                sb.append(CsvWriter.format(row, delimiter)).append("\n");
            }
            CsvTable table = CsvReader.read(TestData.writeText(".csv", sb.toString()), true, delimiter);
            boolean same = table.rowCount() == rows.length;
            for(int r = 0; r < rows.length && same; r++){
                for(int c = 0; c < 2; c++){
                    same &= table.get(r, c).equals(rows[r][c]);
                }
            }
            check("round trip with delimiter code " + (int) delimiter, same);
        }
    }

    private static void testRestoreParts(){

        Imputer imputer = Imputer.restore(Imputer.Strategy.MEAN, new double[]{1.5, 2.5});
        Matrix filled = imputer.transform(new Matrix(new double[][]{{Double.NaN, 7}, {3, Double.NaN}}));
        check("restored imputer fills with the given numbers", filled.get(0, 0) == 1.5 && filled.get(1, 1) == 2.5 && filled.get(0, 1) == 7.0);
        expectThrows("imputer without columns", () -> Imputer.restore(Imputer.Strategy.MEAN, new double[0]));
        expectThrows("imputer with a NaN fill", () -> Imputer.restore(Imputer.Strategy.MEAN, new double[]{Double.NaN}));

        Matrix data = new Matrix(new double[][]{{1, 10}, {2, 20}, {6, 60}});
        StandardScaler fitted = new StandardScaler();
        fitted.fit(data);
        StandardScaler restored = StandardScaler.restore(fitted.getMean(), fitted.getStd());
        check("restored scaler gives the same numbers as the fitted one", restored.transform(data).approxEquals(fitted.transform(data), 0.0));
        expectThrows("scaler with std 0", () -> StandardScaler.restore(new double[]{1}, new double[]{0}));
        expectThrows("scaler with different lengths", () -> StandardScaler.restore(new double[]{1, 2}, new double[]{1}));
        expectThrows("scaler with a NaN mean", () -> StandardScaler.restore(new double[]{Double.NaN}, new double[]{1}));

        OneHotEncoder encoder = OneHotEncoder.restore(new String[]{"b", "a", "c"});
        check("restored encoder keeps the given order", encoder.indexOf("b") == 0 && encoder.indexOf("a") == 1 && encoder.indexOf("c") == 2 && encoder.size() == 3);
        check("unknown category", encoder.indexOf("z") == -1);
        expectThrows("encoder with a repeated category", () -> OneHotEncoder.restore(new String[]{"a", "a"}));
        expectThrows("encoder without categories", () -> OneHotEncoder.restore(new String[0]));
    }

    private static final String CSV = "x,y,color,konst,id,junk,label\n"
        + "1,10,Red,k,1,j1,a\n"
        + "2,20,red,k,2,j2,b\n"
        + "3,30,Blue,k,3,j3,a\n"
        + "?,40,blue,k,4,j4,b\n"
        + "5,50,?,k,5,j5,a\n"
        + "6,60,green,k,6,j6,b\n"
        + "1000,70,purple,k,7,j7,a\n"
        + ",80,Red,k,8,j8,b\n";

    private static final int[] TRAIN = {0, 1, 2, 3, 4, 5};

    private static CsvTable table(String csv){
        return CsvReader.read(TestData.writeText(".csv", csv), true);
    }

    private static TablePreprocessor fit(CsvTable t, DataOptions options){
        TablePreprocessor p = new TablePreprocessor(options);
        p.fit(t, TRAIN, 6, TableProfiler.profile(t, null, options), new DataReport());
        return p;
    }

    private static TablePreprocessor roundTrip(TablePreprocessor p){
        List<String> lines = new ArrayList<>();
        PreprocessorIO.write(p, lines);
        return PreprocessorIO.read(new LineCursor(lines, "test"));
    }

    private static void testPreprocessorRoundTrip(){
        CsvTable t = table(CSV);
        TablePreprocessor original = fit(t, new DataOptions().maxCategories(5).missingIndicators(true));
        TablePreprocessor loaded = roundTrip(original);

        check("same feature names", Arrays.equals(original.getFeatureNames(), loaded.getFeatureNames()));
        check("same dropped columns", original.getDroppedColumns().equals(loaded.getDroppedColumns()));
        check("same numeric and categorical columns", original.getNumericColumns().equals(loaded.getNumericColumns())
            && original.getCategoricalColumns().equals(loaded.getCategoricalColumns()));

        check("identical output for the rows it was fitted on", original.transform(t, null, null, "all").approxEquals(loaded.transform(t, null, null, "all"), 0.0));
        CsvTable fresh = table("color,y,x\nneon,55,\nRed,12,3.5\n(missing),40,9\n");
        check("identical output for new data", original.transform(fresh, null, null, "new").approxEquals(loaded.transform(fresh, null, null, "new"), 0.0));

        DataReport a = new DataReport();
        DataReport b = new DataReport();
        original.transform(fresh, null, a, "new");
        loaded.transform(fresh, null, b, "new");
        check("identical warnings", a.getMessages().equals(b.getMessages()));
    }

    private static void testRoundTripWithOptions(){
        String csv = "n,c,label\n1,A b,x\n2,a B,y\n3,none,x\n4,-,y\n5,C,x\n6,A B,y\n7,c,x\n8,A B,y\n9,A b,x\n10,C,y\n";
        CsvTable t = table(csv);
        DataOptions options = new DataOptions().missingToken("none").missingToken("-").badNumbersAsMissing(true).ignoreCase(true);
        TablePreprocessor original = new TablePreprocessor(options);
        original.fit(t, TableProfiler.allRows(10), 2, TableProfiler.profile(t, null, options), new DataReport());
        TablePreprocessor loaded = roundTrip(original);

        check("extra missing tokens survive", loaded.getOptions().isMissing("none") && loaded.getOptions().isMissing("-"));
        check("ignore case survives", loaded.getOptions().isIgnoringCase() && loaded.getOptions().normalize("A B").equals("a b"));
        check("bad numbers setting survives", loaded.getOptions().isBadNumbersAsMissing());

        CsvTable fresh = table("n,c\noops,A B\n5,-\n");
        check("same output with those options", original.transform(fresh, null, null, "x").approxEquals(loaded.transform(fresh, null, null, "x"), 0.0));

        TablePreprocessor strict = new TablePreprocessor(new DataOptions().ignoreCase(false));
        strict.fit(t, TableProfiler.allRows(10), 2, TableProfiler.profile(t, null, new DataOptions().ignoreCase(false)), new DataReport());
        check("case sensitivity survives", !roundTrip(strict).getOptions().isIgnoringCase());
    }

    private static void testRoundTripWithoutNumericColumns(){
        CsvTable t = table("c,label\nred,a\nblue,b\nred,a\ngreen,b\nblue,a\nred,b\n");
        DataOptions options = new DataOptions();
        TablePreprocessor original = new TablePreprocessor(options);
        original.fit(t, TableProfiler.allRows(6), 1, TableProfiler.profile(t, null, options), new DataReport());
        TablePreprocessor loaded = roundTrip(original);
        check("only categorical, same output", original.transform(t, null, null, "x").approxEquals(loaded.transform(t, null, null, "x"), 0.0));
        check("no numeric columns", loaded.getNumericColumns().isEmpty());
    }

    private static void testRoundTripWithoutScaling(){
        CsvTable t = table(CSV);
        TablePreprocessor original = fit(t, new DataOptions().maxCategories(5).scale(false));
        TablePreprocessor loaded = roundTrip(original);
        check("without scaling the numbers stay as they are", loaded.transform(t, null, null, "x").get(6, 0) == 1000.0);
        check("same output", original.transform(t, null, null, "x").approxEquals(loaded.transform(t, null, null, "x"), 0.0));
    }

    private static void testRoundTripKeepsEveryDigit(){
        String csv = "x,y,label\n1,0.1,a\n2,0.7,b\n2,0.3,a\n?,0.9,b\n1,?,a\n2,0.2,b\n2,0.45,a\n5,0.6,b\n3,0.33,a\n4,0.77,b\n";
        CsvTable t = table(csv);
        for(Imputer.Strategy strategy : Imputer.Strategy.values()){
            DataOptions options = new DataOptions().imputation(strategy);
            TablePreprocessor original = new TablePreprocessor(options);
            original.fit(t, TableProfiler.allRows(10), 2, TableProfiler.profile(t, null, options), new DataReport());
            TablePreprocessor loaded = roundTrip(original);

            CsvTable fresh = table("x,y\n?,?\n2.5,0.123456789\n");
            check("every digit is kept (" + strategy + ")", original.transform(fresh, null, null, "x").approxEquals(loaded.transform(fresh, null, null, "x"), 0.0));
            check("the training rows too (" + strategy + ")", original.transform(t, null, null, "x").approxEquals(loaded.transform(t, null, null, "x"), 0.0));
        }
    }

    private static void testReadErrors(){
        CsvTable t = table(CSV);
        List<String> good = new ArrayList<>();
        PreprocessorIO.write(fit(t, new DataOptions().maxCategories(5)), good);

        List<String> noCategories = new ArrayList<>(good);
        int at = -1;
        for(int i = 0; i < noCategories.size(); i++){
            if(noCategories.get(i).startsWith("cat\t")){
                at = i;
            }
        }
        noCategories.set(at, noCategories.get(at).replaceAll("\t\\d+$", "\t0"));
        String zero = messageOf(() -> PreprocessorIO.read(new LineCursor(noCategories, "p")));
        check("a column that claims zero categories, got " + zero, zero != null && zero.contains("claims to have 0 categories"));

        List<String> repeated = new ArrayList<>(good);
        for(int i = 0; i < repeated.size(); i++){
            if(repeated.get(i).startsWith("value\tblue")){
                repeated.set(i, "value\tgreen");
            }
        }
        String twice = messageOf(() -> PreprocessorIO.read(new LineCursor(repeated, "p")));
        check("a category twice, got " + twice, twice != null && twice.contains("appears twice"));

        List<String> badStrategy = new ArrayList<>(good);
        badStrategy.set(2, "imputation\tMODE");
        String strategy = messageOf(() -> PreprocessorIO.read(new LineCursor(badStrategy, "p")));
        check("unknown imputation, got " + strategy, strategy != null && strategy.contains("unknown imputation 'MODE'"));

        List<String> cut = new ArrayList<>(good.subList(0, good.size() - 3));
        String ended = messageOf(() -> PreprocessorIO.read(new LineCursor(cut, "p")));
        check("file cut short, got " + ended, ended != null && ended.contains("ended too early"));

        List<String> badStd = new ArrayList<>(good);
        for(int i = 0; i < badStd.size(); i++){
            if(badStd.get(i).startsWith("num\t")){
                String[] f = badStd.get(i).split("\t");
                f[5] = "0.0";
                badStd.set(i, String.join("\t", f));
                break;
            }
        }
        String std = messageOf(() -> PreprocessorIO.read(new LineCursor(badStd, "p")));
        check("a standard deviation of 0, got " + std, std != null && std.contains("cannot be used"));
    }
}
