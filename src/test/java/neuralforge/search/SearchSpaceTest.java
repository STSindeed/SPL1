package neuralforge.search;

import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import static neuralforge.TestHelper.*;

public class SearchSpaceTest{

    public static void main(String[] args){
        testGrid();
        testGridOrder();
        testGridSize();
        testGridOfOneSetting();
        testRandom();
        testRandomIsReproducible();
        testRandomInsideSpace();
        testRandomWithSmallSpace();
        testRandomWithAlmostUsedUpSpace();
        testErrors();
        finish();
    }

    private static SearchSpace space(String... keyAndSpec){
        SearchSpace space = new SearchSpace();
        for(int i = 0; i < keyAndSpec.length; i += 2){
            space.add(keyAndSpec[i], ParamSpec.parse(keyAndSpec[i + 1]));
        }
        return space;
    }

    private static void testGrid(){
        SearchSpace space = space("a", "grid x | y", "b", "grid 1 | 2 | 3");
        List<Map<String, String>> grid = space.grid();
        check("2 x 3 combinations", grid.size() == 6 && space.gridSize() == 6);

        Set<String> unique = new HashSet<>();
        boolean complete = true;
        for(Map<String, String> candidate : grid){
            unique.add(candidate.toString());
            complete &= candidate.size() == 2 && candidate.containsKey("a") && candidate.containsKey("b");
        }
        check("all different", unique.size() == 6);
        check("every candidate has every setting", complete);
        check("keys", space.keys().toString().equals("[a, b]"));
        check("get", space.get("a").size() == 2);
    }

    private static void testGridOrder(){
        List<Map<String, String>> grid = space("a", "grid x | y", "b", "grid 1 | 2 | 3").grid();
        String order = "";
        for(Map<String, String> candidate : grid){
            order += candidate.get("a") + candidate.get("b") + " ";
        }
        check("order, got " + order, order.equals("x1 x2 x3 y1 y2 y3 "));

        List<Map<String, String>> three = space("a", "grid 0 | 1", "b", "grid 0 | 1", "c", "grid 0 | 1").grid();
        String bits = "";
        for(Map<String, String> candidate : three){
            bits += candidate.get("a") + candidate.get("b") + candidate.get("c") + " ";
        }
        check("counting in binary, got " + bits, bits.equals("000 001 010 011 100 101 110 111 "));
    }

    private static void testGridSize(){
        check("a product", space("a", "grid 1 | 2", "b", "range 1 4 1", "c", "grid x | y | z").gridSize() == 24);

        SearchSpace huge = new SearchSpace();
        for(int i = 0; i < 12; i++){
            huge.add("k" + i, ParamSpec.parse("range 1 100 1"));
        }
        check("a huge grid saturates instead of overflowing", huge.gridSize() == Long.MAX_VALUE);
        expectThrows("a huge grid cannot be listed", () -> huge.grid());

        SearchSpace endless = space("a", "grid 1 | 2", "b", "uniform 0 1");
        check("not finite", !endless.isFinite());
        expectThrows("no grid of an endless space", () -> endless.gridSize());
        expectThrows("no grid list of an endless space", () -> endless.grid());
        check("finite", space("a", "grid 1 | 2").isFinite());
    }

    private static void testGridOfOneSetting(){
        List<Map<String, String>> grid = space("only", "grid a | b | c").grid();
        check("one setting", grid.size() == 3 && grid.get(2).get("only").equals("c"));
        check("a single value gives a single candidate", space("a", "grid 1").grid().size() == 1);
    }

    private static void testRandom(){
        SearchSpace space = space("lr", "log 0.0001 0.1", "drop", "uniform 0 0.5", "h", "grid 8 | 16");
        List<Map<String, String>> candidates = space.random(25, 1);
        check("the number asked for", candidates.size() == 25);

        Set<String> unique = new HashSet<>();
        for(Map<String, String> candidate : candidates){
            unique.add(candidate.toString());
        }
        check("all different", unique.size() == 25);
        check("every candidate has every setting in the order of the space", candidates.get(0).keySet().toString().equals("[lr, drop, h]"));
    }

    private static void testRandomIsReproducible(){
        SearchSpace space = space("lr", "log 0.0001 0.1", "h", "grid 8 | 16 | 32");
        check("same seed, same candidates", space.random(10, 7).toString().equals(space.random(10, 7).toString()));
        check("another seed, other candidates", !space.random(10, 7).toString().equals(space.random(10, 8).toString()));
    }

    private static void testRandomInsideSpace(){
        SearchSpace space = space("lr", "log 0.001 0.1", "drop", "uniform 0 0.4", "n", "int 3 7", "h", "grid a | b");
        boolean inside = true;
        for(Map<String, String> candidate : space.random(60, 3)){
            double lr = Double.parseDouble(candidate.get("lr"));
            double drop = Double.parseDouble(candidate.get("drop"));
            int n = Integer.parseInt(candidate.get("n"));
            inside &= lr >= 0.00099 && lr <= 0.1001 && drop >= 0 && drop <= 0.4 && n >= 3 && n <= 7 && (candidate.get("h").equals("a") || candidate.get("h").equals("b"));
        }
        check("every value is inside its specification", inside);
    }

    private static void testRandomWithSmallSpace(){
        SearchSpace space = space("a", "grid x | y", "b", "grid 1 | 2 | 3");
        List<Map<String, String>> candidates = space.random(20, 5);
        Set<String> unique = new HashSet<>();
        for(Map<String, String> candidate : candidates){
            unique.add(candidate.toString());
        }
        check("all 6, each once", candidates.size() == 6 && unique.size() == 6);
        check("not in grid order (shuffled)", !candidates.toString().equals(space.grid().toString()));
        check("exactly as many as asked when the space is exactly that big", space.random(6, 5).size() == 6);
    }

    private static void testRandomWithAlmostUsedUpSpace(){
        SearchSpace space = space("n", "int 1 3");
        List<Map<String, String>> candidates = space.random(10, 4);
        check("it gives up with the 3 that exist, got " + candidates.size(), candidates.size() == 3);
    }

    private static void testErrors(){
        SearchSpace space = space("a", "grid 1 | 2");
        expectThrows("the same setting twice", () -> space.add("a", ParamSpec.parse("grid 3")));
        expectThrows("no trials", () -> space.random(0, 1));
        check("an empty space", new SearchSpace().isEmpty() && !space.isEmpty());
    }
}
