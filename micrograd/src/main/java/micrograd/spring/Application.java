package micrograd.spring;

import java.io.IOException;
import java.util.List;

import org.springframework.boot.ApplicationArguments;
import org.springframework.boot.ApplicationRunner;
import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;

import lombok.extern.log4j.Log4j2;
import micrograd.Micrograd;
import micrograd.MicrogradArguments;

@SpringBootApplication
@Log4j2
public class Application implements ApplicationRunner {

    /**
     * java -jar target/micrograd-1.0.0-SNAPSHOT.jar
     *    -Dspring-boot.run.arguments="--nin=2 --n=100 --epochs=100 --learningRate=0.1 --nouts=16 --nouts=16 --nouts=1"
     */
    public static void main(String[] args) {
        SpringApplication.run(Application.class, args);
    }

    @Override
    public void run(ApplicationArguments args) throws IOException {
        log.info("Application started!");
        final var builder = MicrogradArguments.builder();
        if (args.getSourceArgs().length > 0) {
            log.info("Arguments received: " + String.join(", ", args.getSourceArgs()));
            if (args.containsOption("nin")) {
                builder.nin(Integer.parseInt(args.getOptionValues("nin").get(0)));
            }
            if (args.containsOption("n")) {
                builder.n(Integer.parseInt(args.getOptionValues("n").get(0)));
            }
            if (args.containsOption("epochs")) {
                builder.epochs(Integer.parseInt(args.getOptionValues("epochs").get(0)));
            }
            if (args.containsOption("learningRate")) {
                builder.learningRate(Double.valueOf(args.getOptionValues("learningRate").get(0)));
            }
            if (args.containsOption("nouts")) {
                final List<String> nouts = args.getOptionValues("nouts");
                builder.nouts(nouts.stream().mapToInt(Integer::parseInt).toArray());
            }
        } else {
            log.warn("Using default arguments:\n\t{}", MicrogradArguments.DEFAULT_ARGS);
        }
        new Micrograd().run(builder.build());
        log.info("Application completed!");
    }

}
