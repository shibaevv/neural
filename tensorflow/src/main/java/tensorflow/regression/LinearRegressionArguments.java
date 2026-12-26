package tensorflow.regression;

import lombok.AllArgsConstructor;
import lombok.Builder;
import lombok.Getter;

@Getter
@AllArgsConstructor
@Builder
public class LinearRegressionArguments {

    public static final String DEFAULT_ARGS = "--nin=2 --n=100 --epochs=100 --learningRate=0.1 --storePath=store --modelName=LinearRegression";
    public static final String ARGS_COMMENT =
            "\tnin: Number of input features." + 
            "\n\tn: Number of samples." +
            "\n\tepochs: Number of training epochs/steps." +
            "\n\tlearningRate: Learning Rate." +
            "\n\tmodelName: Model name: relative to ${storePath}/models/${modelName}" +
            "\n\tstorePath: The path where the files containing: the saved model ${storePath}/models/${modelName}";

    /** Number of input features. */
    @Builder.Default
    private int nin = 2;

    /** Number of examples. */
    @Builder.Default
    private int n = 100;

    /** Number of training epochs/steps. */
    @Builder.Default
    private int epochs = 100;

    /** Learning Rate. */
    @Builder.Default
    private float learningRate = 0.1f;

    /** The path where the files containing:<br/>
     *  the saved model ${storePath}/models/${modelName}
     */
    @Builder.Default
    private String storePath = "store";

    /** Model name: relative to ${storePath}/models/${modelName} */
    @Builder.Default
    private String modelName = "LinearRegression";

}
