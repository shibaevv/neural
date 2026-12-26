/*
 *  Copyright 2021, 2024 The TensorFlow Authors. All Rights Reserved.
 *
 *  Licensed under the Apache License, Version 2.0 (the "License");
 *  you may not use this file except in compliance with the License.
 *  You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 *  Unless required by applicable law or agreed to in writing, software
 *  distributed under the License is distributed on an "AS IS" BASIS,
 *  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 *  See the License for the specific language governing permissions and
 *  limitations under the License.
 *  =======================================================================
 */

package tensorflow.cnn;
/*

From the web page this is the output dictionary

num_detections: a tf.int tensor with only one value, the number of detections [N].
detection_boxes: a tf.float32 tensor of shape [N, 4] containing bounding box coordinates in the following order: [ymin, xmin, ymax, xmax].
detection_classes: a tf.int tensor of shape [N] containing detection class index from the label file.
detection_scores: a tf.float32 tensor of shape [N] containing detection scores.
raw_detection_boxes: a tf.float32 tensor of shape [1, M, 4] containing decoded detection boxes without Non-Max suppression. M is the number of raw detections.
raw_detection_scores: a tf.float32 tensor of shape [1, M, 90] and contains class score logits for raw detection boxes. M is the number of raw detections.
detection_anchor_indices: a tf.float32 tensor of shape [N] and contains the anchor indices of the detections after NMS.
detection_multiclass_scores: a tf.float32 tensor of shape [1, N, 90] and contains class score distribution (including background) for detection boxes in the image including background class.

However using
venv\Scripts\python.exe venv\Lib\site-packages\tensorflow\python\tools\saved_model_cli.py show --dir models\faster_rcnn_inception_resnet_v2_1024x1024 --all
2021-03-19 12:25:37.000143: I tensorflow/stream_executor/platform/default/dso_loader.cc:49] Successfully opened dynamic library cudart64_110.dll

MetaGraphDef with tag-set: 'serve' contains the following SignatureDefs:

signature_def['__saved_model_init_op']:
  The given SavedModel SignatureDef contains the following input(s):
  The given SavedModel SignatureDef contains the following output(s):
    outputs['__saved_model_init_op'] tensor_info:
        dtype: DT_INVALID
        shape: unknown_rank
        name: NoOp
  Method name is:

signature_def['serving_default']:
  The given SavedModel SignatureDef contains the following input(s):
    inputs['input_tensor'] tensor_info:
        dtype: DT_UINT8
        shape: (1, -1, -1, 3)
        name: serving_default_input_tensor:0
  The given SavedModel SignatureDef contains the following output(s):
    outputs['detection_anchor_indices'] tensor_info:
        dtype: DT_FLOAT
        shape: (1, 300)
        name: StatefulPartitionedCall:0
    outputs['detection_boxes'] tensor_info:
        dtype: DT_FLOAT
        shape: (1, 300, 4)
        name: StatefulPartitionedCall:1
    outputs['detection_classes'] tensor_info:
        dtype: DT_FLOAT
        shape: (1, 300)
        name: StatefulPartitionedCall:2
    outputs['detection_multiclass_scores'] tensor_info:
        dtype: DT_FLOAT
        shape: (1, 300, 91)
        name: StatefulPartitionedCall:3
    outputs['detection_scores'] tensor_info:
        dtype: DT_FLOAT
        shape: (1, 300)
        name: StatefulPartitionedCall:4
    outputs['num_detections'] tensor_info:
        dtype: DT_FLOAT
        shape: (1)
        name: StatefulPartitionedCall:5
    outputs['raw_detection_boxes'] tensor_info:
        dtype: DT_FLOAT
        shape: (1, 300, 4)
        name: StatefulPartitionedCall:6
    outputs['raw_detection_scores'] tensor_info:
        dtype: DT_FLOAT
        shape: (1, 300, 91)
        name: StatefulPartitionedCall:7
  Method name is: tensorflow/serving/predict

Defined Functions:
  Function Name: '__call__'
    Option #1
      Callable with:
        Argument #1
          input_tensor: TensorSpec(shape=(1, None, None, 3), dtype=tf.uint8, name='input_tensor')

So it appears there's a discrepancy between the web page and running saved_model_cli as
num_detections: a tf.int tensor with only one value, the number of detections [N].
but the actual tensor is DT_FLOAT according to saved_model_cli
also the web page states
detection_classes: a tf.int tensor of shape [N] containing detection class index from the label file.
but again the actual tensor is DT_FLOAT according to saved_model_cli.
*/


import java.io.File;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

import org.tensorflow.Graph;
import org.tensorflow.Result;
import org.tensorflow.SavedModelBundle;
import org.tensorflow.Session;
import org.tensorflow.Tensor;
import org.tensorflow.ndarray.FloatNdArray;
import org.tensorflow.ndarray.Shape;
import org.tensorflow.op.Ops;
import org.tensorflow.op.core.Placeholder;
import org.tensorflow.op.image.DecodeJpeg;
import org.tensorflow.op.image.EncodeJpeg;
import org.tensorflow.types.TFloat32;
import org.tensorflow.types.TString;
import org.tensorflow.types.TUint8;

import lombok.extern.log4j.Log4j2;
import tensorflow.CnnArguments;

/**
 * Loads an image using ReadFile and DecodeJpeg and then uses the saved model
 * to detect objects with a detection score greater than 0.3
 * Uses the DrawBounding boxes
 */
@Log4j2
public class FasterRcnnInception {

    private String buildPath(Path dirPath, String name) throws IOException {
        if (Files.notExists(dirPath)) {
            Files.createDirectories(dirPath);
        }
        var path = dirPath.toString();
        path = path.endsWith(File.separator) ? path : path + File.separator;
        path += name;
        return path;
    }

    public void run(CnnArguments args) throws IOException {
        final var storePath = args.getStorePath();
        final var modelName = args.getModelName();
        final var modelPath = buildPath(Path.of(storePath, "models"), modelName);
        final var imageName = args.getImageName();
        final var inputImagePath = buildPath(Path.of(storePath, "images", "input"), imageName);
        final var outputPath = buildPath(Path.of(storePath, "images", "output"), imageName);
        // load saved model
        final var model = SavedModelBundle.load(modelPath, "serve");
        try (final Graph g = new Graph(); final Session s = new Session(g)) {
            final var tf = Ops.create(g);
            final var fileName = tf.constant(inputImagePath);
            final var readFile = tf.io.readFile(fileName);
            final var options = DecodeJpeg.channels(3L);
            final var decodeImage = tf.image.decodeJpeg(readFile.contents(), options);
            // fetch image from file
            final long[] imageShapeArray;
            final var runner = s.runner();
            try (final var shapeResult = runner.fetch(decodeImage).run()) {
                final var imageShape = shapeResult.get(0).shape();
                imageShapeArray = imageShape.asArray();
            }
            // reshape the tensor to 4D for input to model
            final var reshape = tf.reshape(decodeImage,
                tf.array(1,
                    imageShapeArray[0],
                    imageShapeArray[1],
                    imageShapeArray[2]
                )
            );
            try (final var reshapeResult = s.runner().fetch(reshape).run()) {
                final var reshapeTensor = (TUint8) reshapeResult.get(0);
                final Map<String, Tensor> feedDict = new HashMap<>();
                // The given SavedModel SignatureDef input
                feedDict.put("input_tensor", reshapeTensor);
                // The given SavedModel MetaGraphDef key
                // detection_classes, detectionBoxes etc. are model output names
                try (final Result outputTensorMap = model.function("serving_default").call(feedDict)) {
                    log.info("feedDict={}", feedDict); // {input_tensor=DenseTUint8(shape=[1, 900, 1352, 3])}
                    final var numDetections = (TFloat32) outputTensorMap.get("num_detections").get();
                    final var numDetects = (int) numDetections.getFloat(0);
                    if (numDetects == 0) {
                        log.warn("No objects detected for this image: {}", inputImagePath);
                        return;
                    }
                    //
                    log.info("{} objects detected for this image: {}", numDetects, inputImagePath);
                    final var detectionBoxes = (TFloat32) outputTensorMap.get("detection_boxes").get();
                    final var detectionScores = (TFloat32) outputTensorMap.get("detection_scores").get();
                    final List<FloatNdArray> boxArray = new ArrayList<>();
                    // TODO: tf.image.combinedNonMaxSuppression
                    for (int n = 0; n < numDetects; n++) {
                        // put probability and position in outputMap
                        final var detectionScore = detectionScores.getFloat(0, n);
                        // only include those classes with detection score greater than 0.3f
                        if (detectionScore > 0.3f) {
                            boxArray.add(detectionBoxes.get(0, n));
                        }
                    }
                    /* These values are also returned by the FasterRCNN, but we don't use them in this example.
                     * TFloat32 detectionClasses = (TFloat32) outputTensorMap.get("detection_classes").get();
                     * TFloat32 rawDetectionBoxes = (TFloat32) outputTensorMap.get("raw_detection_boxes").get();
                     * TFloat32 rawDetectionScores = (TFloat32) outputTensorMap.get("raw_detection_scores").get();
                     * TFloat32 detectionAnchorIndices = (TFloat32) outputTensorMap.get("detection_anchor_indices").get();
                     * TFloat32 detectionMulticlassScores = (TFloat32) outputTensorMap.get("detection_multiclass_scores").get();
                     */
                    // 2-D. A list of RGBA colors to cycle through for the boxes.
                    final var colors = tf.constant(new float[][]{
                            {0.9f, 0.3f, 0.3f, 0.0f},
                            {0.3f, 0.3f, 0.9f, 0.0f},
                            {0.3f, 0.9f, 0.3f, 0.0f}
                    });
                    final var boxesShape = Shape.of(1, boxArray.size(), 4);
                    // 3-D with shape `[batch, num_bounding_boxes, 4]` containing bounding boxes
                    try (final var boxes = TFloat32.tensorOf(boxesShape)) {
                        // batch size of 1
                        boxes.setFloat(1, 0, 0, 0);
                        int boxCount = 0;
                        for (final FloatNdArray floatNdArray : boxArray) {
                            boxes.set(floatNdArray, 0, boxCount++);
                        }
                        // Placeholders for boxes and path to outputimage
                        final var boxesPlaceHolder = tf.placeholder(TFloat32.class, Placeholder.shape(boxesShape));
                        final var outImagePathPlaceholder = tf.placeholder(TString.class);
                        // Create JPEG from the Tensor with quality of 100%
                        final var jpgOptions = EncodeJpeg.quality(100L);
                        // convert the 4D input image to normalised 0.0f - 1.0f
                        // Draw bounding boxes using boxes tensor and list of colors
                        // multiply by 255 then reshape and recast to TUint8 3D tensor
                        final var writeFile = tf.io.writeFile(outImagePathPlaceholder,
                            tf.image.encodeJpeg(
                                tf.dtypes.cast(tf.reshape(
                                    tf.math.mul(
                                        tf.image.drawBoundingBoxes(tf.math.div(
                                                tf.dtypes.cast(tf.constant(reshapeTensor), TFloat32.class),
                                                tf.constant(255.0f)
                                            ),
                                            boxesPlaceHolder, colors),
                                        tf.constant(255.0f)
                                    ),
                                    tf.array(
                                        imageShapeArray[0],
                                        imageShapeArray[1],
                                        imageShapeArray[2]
                                    )
                                ), TUint8.class),
                                jpgOptions));
                        // output the JPEG to file
                        s.runner().feed(outImagePathPlaceholder,
                            TString.scalarOf(outputPath))
                                .feed(boxesPlaceHolder, boxes)
                                .addTarget(writeFile).run();
                    }
                }
            }
        }
    }

}
