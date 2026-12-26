package tensorflow.spring;

import java.io.IOException;

import org.springframework.boot.ApplicationArguments;
import org.springframework.boot.ApplicationRunner;
import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;

import lombok.extern.log4j.Log4j2;
import tensorflow.regression.LinearRegression;
import tensorflow.regression.LinearRegressionArguments;

@SpringBootApplication
@Log4j2
public class Application implements ApplicationRunner {

    /**
     * java -jar target/tensorflow-1.0.0-SNAPSHOT.jar
     *    -Dspring-boot.run.arguments="--nin=2 --n=100 --epochs=100 --learningRate=0.1"
     */
    public static void main(String[] args) {
        SpringApplication.run(Application.class, args);
    }

    @Override
    public void run(ApplicationArguments args) throws IOException {
        log.info("Application started!");
        final var builder = LinearRegressionArguments.builder();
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
                builder.learningRate(Float.valueOf(args.getOptionValues("learningRate").get(0)));
            }
            if (args.containsOption("storePath")) {
                builder.storePath(args.getOptionValues("storePath").get(0));
            }
            if (args.containsOption("modelName")) {
                builder.storePath(args.getOptionValues("modelName").get(0));
            }
        } else {
            log.warn("Using default arguments: {}\n{}", LinearRegressionArguments.DEFAULT_ARGS, LinearRegressionArguments.ARGS_COMMENT);
        }
        new LinearRegression().run(builder.build());
        log.info("Application completed!");
    }

}
