var APP_CONFIG = {
  "modelName": "Quality Classifier",
  "modelVersion": "1.0.0",
  "modelPath": "model.json",
  "labelsPath": "labels.json",

  "input": {
    "size": [224, 224],
    "channels": 3,
    "normalization": "none"
  },

  "outputs": [
    {
      "name": "predictions",
      "type": "classification",
      "activation": "softmax"
    }
  ],

  "confidenceThreshold": 0.5,

  "display": {
    "boxColor": "#FF0000",
    "boxLineWidth": 3,
    "labelFontSize": 14
  }
};
