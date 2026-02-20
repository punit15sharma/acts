// This file is part of the Acts project.
//
// Copyright (C) 2020 CERN for the benefit of the Acts project
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

#include "ActsPlugins/Onnx/MLHitSearch.hpp"
#include <cassert>
#include <stdexcept>
#include <algorithm>

// prediction function
std::vector<float> ActsPlugins::MLDetectorClassifier::predictVolumeAndLayer(std::vector<float>& inputFeatures) const {

  // run the model over the input
  std::vector<float> outputTensor = runONNXInference(inputFeatures);
  
  // The output should contain volume and layer predictions
  // Assuming the model outputs volume predictions first, then layer predictions
  // We need to split the output and find argmax for each
  // For now, assuming output format: [volume_probs..., layer_probs...]
  // This is a simplified version - adjust based on actual model output format
  std::size_t halfSize = outputTensor.size() / 2;
  std::vector<float> volumeVec(outputTensor.begin(), outputTensor.begin() + halfSize);
  std::vector<float> layerVec(outputTensor.begin() + halfSize, outputTensor.end());
  
  auto predVolume = static_cast<std::size_t>(arg_max(volumeVec));
  auto predLayer = static_cast<std::size_t>(arg_max(layerVec));
  
  // Output as floats to ensure the type is correct for ML hit predictor
  // Assuming 45 is the total number of possible volume+layer combinations
  std::vector<float> outputs(45, 0);
  outputs[predVolume] = 1;
  outputs[predLayer + halfSize] = 1;
  
  return outputs;
}

// prediction function
std::vector<float> ActsPlugins::MLHitPredictor::PredictHitCoordinate(std::vector<float>& inputFeatures) const {
  // run the model over the input
  std::vector<float> outputTensor = runONNXInference(inputFeatures);
  
  // Extract x, y, z coordinates from output
  float output_x = outputTensor[0];
  float output_y = outputTensor[1];
  float output_z = outputTensor[2];
  
  std::vector<float> output = {output_x, output_y, output_z};
  return output;
}

// Simple hit predictor: takes flat (windowSize-1)*3 coords, returns {x,y,z}
std::vector<float> ActsPlugins::MLSimpleHitPredictor::predictNextHit(
    std::vector<float>& windowCoords) const {
  std::vector<float> outputTensor = runONNXInference(windowCoords);
  return {outputTensor[0], outputTensor[1], outputTensor[2]};
}
