package neuralforge.search;

import neuralforge.data.Shuffler;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.Set;

public class SearchSpace{

    private final Map<String, ParamSpec> specs = new LinkedHashMap<>();

    public void add(String key, ParamSpec spec){
        if(specs.containsKey(key)){
            throw new IllegalArgumentException("'" + key + "' is in the search space twice");
        }
        specs.put(key, spec);
    }

    public List<String> keys(){
        return new ArrayList<>(specs.keySet());
    }

    public ParamSpec get(String key){
        return specs.get(key);
    }

    public boolean isEmpty(){
        return specs.isEmpty();
    }

    public boolean isFinite(){
        for(ParamSpec spec : specs.values()){
            if(!spec.isFinite()){
                return false;
            }
        }
        return true;
    }

    public long gridSize(){
        if(!isFinite()){
            throw new IllegalStateException("the search space has settings with endlessly many values, so there is no grid");
        }
        long size = 1;
        for(ParamSpec spec : specs.values()){
            long n = spec.size();
            if(size > Long.MAX_VALUE / n){
                return Long.MAX_VALUE;
            }
            size *= n;
        }
        return size;
    }

    public List<Map<String, String>> grid(){
        long total = gridSize();
        if(total > Integer.MAX_VALUE){
            throw new IllegalStateException("the grid has too many combinations (" + total + ")");
        }
        List<String> keys = keys();
        List<List<String>> values = new ArrayList<>();
        for(String key : keys){
            values.add(specs.get(key).values());
        }

        List<Map<String, String>> candidates = new ArrayList<>();
        int[] digit = new int[keys.size()];
        for(long n = 0; n < total; n++){
            Map<String, String> candidate = new LinkedHashMap<>();
            for(int i = 0; i < keys.size(); i++){
                candidate.put(keys.get(i), values.get(i).get(digit[i]));
            }
            candidates.add(candidate);

            int position = keys.size() - 1;
            while(position >= 0){
                digit[position]++;
                if(digit[position] < values.get(position).size()){
                    break;
                }
                digit[position] = 0;
                position--;
            }
        }
        return candidates;
    }

    public List<Map<String, String>> random(int trials, long seed){
        if(trials < 1){
            throw new IllegalArgumentException("trials must be at least 1, got " + trials);
        }
        Random rng = new Random(seed);

        if(isFinite() && gridSize() <= trials){
            List<Map<String, String>> all = grid();
            int[] order = Shuffler.range(all.size());
            Shuffler.shuffle(order, rng);
            List<Map<String, String>> shuffled = new ArrayList<>();
            for(int index : order){
                shuffled.add(all.get(index));
            }
            return shuffled;
        }

        List<String> keys = keys();
        Set<String> seen = new LinkedHashSet<>();
        List<Map<String, String>> candidates = new ArrayList<>();
        long attempts = 0;
        while(candidates.size() < trials && attempts < 50L * trials){
            attempts++;
            Map<String, String> candidate = new LinkedHashMap<>();
            for(String key : keys){
                candidate.put(key, specs.get(key).sample(rng));
            }
            if(seen.add(candidate.toString())){
                candidates.add(candidate);
            }
        }
        return candidates;
    }
}
