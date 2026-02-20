var MODEL_REGISTRY = [
    {
        id: "gatekeeper_v2",
        modelName: "Gatekeeper V2",
        modelVersion: "2.0.0",
        modelPath: "models/Gatekeeper_V2/graph/model.json",
        modelFormat: "graph",
        status: "ready",

        labels: ["bad", "good"],

        input: {
            size: [224, 224],
            channels: 3,
            normalization: "none"
        },

        outputs: [
            {
                name: "predictions",
                type: "binary",
                activation: "sigmoid",
                positiveIndex: 1
            }
        ],

        confidenceThreshold: 0.7,

        display: {
            boxColor: "#FF5555",
            boxLineWidth: 3,
            labelFontSize: 14
        }
    },

    {
        id: "filtrex_cooler_detector",
        modelName: "Filtrex Cooler Detector",
        modelVersion: "1.0.0",
        modelPath: "models/filtrex_cooler_detector/model.json",
        status: "ready",

        labels: [
            "Cooler - After Cleaning Coils",
            "Cooler - Before Cleaning Coils",
            "Cooler - Data Sticker",
            "Cooler - New Cleaned Foam Media",
            "Cooler - black hawk cleaner on coil"
        ],

        input: {
            size: [224, 224],
            channels: 3,
            normalization: "divide255"
        },

        outputs: [
            {
                name: "class_output",
                type: "classification",
                activation: "softmax"
            },
            {
                name: "bbox_output",
                type: "bbox",
                format: "XYWH",
                activation: "sigmoid"
            }
        ],

        confidenceThreshold: 0.5,

        display: {
            boxColor: "#FF0000",
            boxLineWidth: 3,
            labelFontSize: 14
        }
    },

    {
        id: "quality_classifier",
        modelName: "Quality Classifier",
        modelVersion: "1.0.0",
        modelPath: "models/quality_classifier/model.json",
        status: "ready",

        labels: ["Bad", "Good", "Unclear"],

        input: {
            size: [224, 224],
            channels: 3,
            normalization: "none"
        },

        outputs: [
            {
                name: "predictions",
                type: "classification",
                activation: "softmax"
            }
        ],

        confidenceThreshold: 0.5,

        display: {
            boxColor: "#22CC66",
            boxLineWidth: 3,
            labelFontSize: 14
        }
    },

    {
        id: "label_detector",
        modelName: "Label / Plate Detector",
        modelVersion: "—",
        modelPath: "models/label_detector/model.json",
        status: "placeholder",

        labels: ["serial_plate", "brand_logo", "model_label"],

        input: {
            size: [320, 320],
            channels: 3,
            normalization: "divide255"
        },

        outputs: [
            {
                name: "class_output",
                type: "classification",
                activation: "softmax"
            },
            {
                name: "bbox_output",
                type: "bbox",
                format: "XYWH",
                activation: "sigmoid"
            }
        ],

        confidenceThreshold: 0.5,

        display: {
            boxColor: "#3399FF",
            boxLineWidth: 2,
            labelFontSize: 14
        }
    },

    {
        id: "brand_classifier",
        modelName: "Brand Classifier",
        modelVersion: "—",
        modelPath: "models/brand_classifier/model.json",
        status: "placeholder",

        labels: ["Carrier", "Trane", "LG", "Lennox", "Goodman"],

        input: {
            size: [224, 224],
            channels: 3,
            normalization: "divide255"
        },

        outputs: [
            {
                name: "predictions",
                type: "classification",
                activation: "softmax"
            }
        ],

        confidenceThreshold: 0.5,

        display: {
            boxColor: "#FF9933",
            boxLineWidth: 3,
            labelFontSize: 14
        }
    },

    {
        id: "qc_defect_classifier",
        modelName: "QC Defect Classifier",
        modelVersion: "1.0.0",
        modelPath: "models/qc_defect_classifier/model.json",
        status: "ready",

        labels: [
            "blur",
            "glare",
            "shadow",
            "angle",
            "cropped",
            "too_far",
            "too_close",
            "low_contrast"
        ],

        input: {
            size: [224, 224],
            channels: 3,
            normalization: "none"
        },

        outputs: [
            {
                name: "defect_predictions",
                type: "multi_label",
                activation: "sigmoid"
            }
        ],

        confidenceThreshold: 0.5,

        perLabelThresholds: {
            blur: 0.604,
            glare: 0.042,
            shadow: 0.434,
            angle: 0.519,
            cropped: 0.428,
            too_far: 0.022,
            too_close: 0.73,
            low_contrast: 0.634
        },

        severityWeights: {
            blur: 0.9,
            glare: 0.7,
            shadow: 0.5,
            angle: 0.8,
            cropped: 1.0,
            too_far: 0.8,
            too_close: 0.6,
            low_contrast: 0.4
        },

        display: {
            boxColor: "#E05555",
            boxLineWidth: 3,
            labelFontSize: 14
        }
    },

    {
        id: "gatekeeper",
        modelName: "Photo Quality Gatekeeper",
        modelVersion: "1.0.0",
        modelPath: "models/Gatekeeper/graph/model.json",
        modelFormat: "graph",
        status: "ready",

        labels: ["bad", "good"],

        input: {
            size: [224, 224],
            channels: 3,
            normalization: "negone_to_one"
        },

        outputs: [
            {
                name: "predictions",
                type: "binary",
                activation: "sigmoid",
                positiveIndex: 1
            }
        ],

        confidenceThreshold: 0.3,

        display: {
            boxColor: "#FF5555",
            boxLineWidth: 3,
            labelFontSize: 14
        }
    },

    {
        id: "gatekeeper_05",
        modelName: "Photo Quality Gatekeeper (0.5)",
        modelVersion: "1.0.0",
        modelPath: "models/Gatekeeper_0.5/graph/model.json",
        modelFormat: "graph",
        status: "ready",

        labels: ["bad", "good"],

        input: {
            size: [224, 224],
            channels: 3,
            normalization: "negone_to_one"
        },

        outputs: [
            {
                name: "predictions",
                type: "binary",
                activation: "sigmoid",
                positiveIndex: 1
            }
        ],

        confidenceThreshold: 0.5,

        display: {
            boxColor: "#FF5555",
            boxLineWidth: 3,
            labelFontSize: 14
        }
    }
];
