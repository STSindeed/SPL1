package neuralforge.cli;

import java.util.ArrayList;
import java.util.List;

public final class ThreadsOption{

    public static class Result{

        private final String[] args;
        private final Integer threads;

        Result(String[] args, Integer threads){
            this.args = args;
            this.threads = threads;
        }

        public String[] getArgs(){
            return args.clone();
        }

        public Integer getThreads(){
            return threads;
        }
    }

    private ThreadsOption(){
    }

    public static Result extract(String[] args){
        List<String> rest = new ArrayList<>();
        Integer threads = null;

        for(int i = 0; i < args.length; i++){
            String arg = args[i];
            String value = null;
            if(arg.equals("--threads")){
                if(i + 1 >= args.length){
                    throw new UsageException("--threads needs a number (0 means as many threads as the computer has processors)");
                }
                value = args[++i];
            }else if(arg.startsWith("--threads=")){
                value = arg.substring("--threads=".length());
            }else{
                rest.add(arg);
                continue;
            }

            if(threads != null){
                throw new UsageException("--threads was given more than once");
            }
            try{
                threads = Integer.parseInt(value.trim());
            }catch(NumberFormatException e){
                throw new UsageException("--threads needs a whole number, got '" + value + "'");
            }
            if(threads < 0 || threads > 1024){
                throw new UsageException("--threads must be between 0 and 1024, got " + threads);
            }
        }
        return new Result(rest.toArray(new String[0]), threads);
    }
}
