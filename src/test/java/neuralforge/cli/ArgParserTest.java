package neuralforge.cli;

import static neuralforge.TestHelper.*;

public class ArgParserTest{

    public static void main(String[] args){
        testPositionals();
        testValueOptions();
        testFlags();
        testRepeatable();
        testErrors();
        testStart();
        finish();
    }

    private static ArgParser parser(){
        return new ArgParser(new String[]{"output", "set"}, new String[]{"force", "quiet"}, new String[]{"set"});
    }

    private static String messageOf(Runnable code){
        try{
            code.run();
        }catch(UsageException e){
            return e.getMessage();
        }catch(RuntimeException e){
            return "wrong exception type " + e.getClass().getName();
        }
        return null;
    }

    private static void testPositionals(){
        ArgParser.Parsed p = parser().parse(new String[]{"cmd", "a.csv", "b.csv"}, 1);
        check("two positionals", p.positionals().size() == 2 && p.positionals().get(0).equals("a.csv") && p.positionals().get(1).equals("b.csv"));
        check("negative number is positional", parser().parse(new String[]{"-5", "-x"}, 0).positionals().size() == 2);
        check("a lone -- is positional", parser().parse(new String[]{"--"}, 0).positionals().size() == 1);
        check("nothing at all", parser().parse(new String[]{}, 0).positionals().isEmpty());
    }

    private static void testValueOptions(){
        ArgParser.Parsed spaced = parser().parse(new String[]{"x", "--output", "out.csv", "y"}, 0);
        check("value after a space", "out.csv".equals(spaced.value("output")));
        check("positionals around it", spaced.positionals().size() == 2 && spaced.positionals().get(1).equals("y"));

        ArgParser.Parsed equals = parser().parse(new String[]{"--output=out.csv"}, 0);
        check("value after =", "out.csv".equals(equals.value("output")));

        check("an equals sign inside the value stays", "a=b".equals(parser().parse(new String[]{"--output=a=b"}, 0).value("output")));
        check("empty value is allowed", "".equals(parser().parse(new String[]{"--output="}, 0).value("output")));
        check("missing option is null", parser().parse(new String[]{"x"}, 0).value("output") == null);
    }

    private static void testFlags(){
        ArgParser.Parsed p = parser().parse(new String[]{"--force", "x"}, 0);
        check("flag is set", p.has("force"));
        check("other flag is not", !p.has("quiet"));
        check("flag does not eat the next argument", p.positionals().size() == 1);
    }

    private static void testRepeatable(){
        ArgParser.Parsed p = parser().parse(new String[]{"--set", "a=1", "--set=b=2", "--set", "c=3"}, 0);
        check("all values in order", p.values("set").toString().equals("[a=1, b=2, c=3]"));
        check("value() gives the last", "c=3".equals(p.value("set")));
        check("no values gives an empty list", p.values("output").isEmpty());
    }

    private static void testErrors(){
        String unknown = messageOf(() -> parser().parse(new String[]{"--outptu", "x"}, 0));
        check("unknown option with a hint, got " + unknown, unknown != null && unknown.contains("unknown option --outptu") && unknown.contains("did you mean 'output'"));

        String far = messageOf(() -> parser().parse(new String[]{"--zzzzzzzz"}, 0));
        check("far option has no hint, got " + far, far != null && !far.contains("did you mean"));

        String missing = messageOf(() -> parser().parse(new String[]{"--output"}, 0));
        check("value missing at the end, got " + missing, missing != null && missing.contains("--output needs a value"));

        String twice = messageOf(() -> parser().parse(new String[]{"--output", "a", "--output", "b"}, 0));
        check("option given twice, got " + twice, twice != null && twice.contains("more than once"));

        String flagValue = messageOf(() -> parser().parse(new String[]{"--force=yes"}, 0));
        check("flag with a value, got " + flagValue, flagValue != null && flagValue.contains("does not take a value"));
    }

    private static void testStart(){
        ArgParser.Parsed p = parser().parse(new String[]{"predict", "--force", "m.nfm"}, 1);
        check("start index", p.has("force") && p.positionals().size() == 1 && p.positionals().get(0).equals("m.nfm"));
        check("the command name itself is not parsed", parser().parse(new String[]{"--notanoption"}, 1).positionals().isEmpty());
    }
}
