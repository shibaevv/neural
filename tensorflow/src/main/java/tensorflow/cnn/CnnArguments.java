package tensorflow.cnn;

import lombok.AllArgsConstructor;
import lombok.Builder;
import lombok.Getter;

@Getter
@AllArgsConstructor
@Builder
public class CnnArguments {

    public static final String DEFAULT_ARGS = "--storePath=store --modelName=FasterRcnnInception --imageName=image.jpg";
    public static final String ARGS_COMMENT =
            "\tstorePath: The path where the files containing:" +
            "\n\tmodelName: Model name: relative to ${storePath}/models/${modelName}" +
            "\n\timageName: Input image name: relative to ${storePath}/images/input";

    /** The path where the files containing:<br/>
     *  the saved model ${storePath}/models/${modelName}<br/>
     *  the input image ${storePath}/images/input<br/>
     *  the output image ${storePath}/images/output
     */
    @Builder.Default
    private String storePath = "store";

    /** Model name: relative to ${storePath}/models/${modelName} */
    @Builder.Default
    private String modelName = "FasterRcnnInception";

    /** Input image name: relative to ${storePath}/images/input
     *  Output image will be stored as: ${storePath}/images/output/${imageName}
     */
    @Builder.Default
    private String imageName = "image.jpg";

}
