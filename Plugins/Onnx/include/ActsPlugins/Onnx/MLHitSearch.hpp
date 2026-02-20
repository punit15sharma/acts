// This file is part of the Acts project.
//
// Copyright (C) 2020 CERN for the benefit of the Acts project
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

#pragma once

#include "ActsPlugins/Onnx/OnnxRuntimeBase.hpp"

#include <vector>
#include <algorithm>

namespace ActsPlugins {
/// @addtogroup onnx_plugin
/// @{

// Specialized class that labels tracks as good/duplicate/fake using a
// deep neural network.
class MLDetectorClassifier : public OnnxRuntimeBase {
  using OnnxRuntimeBase::OnnxRuntimeBase;

 public:
  /// @brief Predict the next-hit volume and layer id
  ///
  /// @param inputFeatures The vector of input features comprising of n hits x,y,z coordinates
  /// normalized such that x,y,z <=|1|
  /// @return One-hot-encoded volume and layer ID
  std::vector<float> predictVolumeAndLayer(std::vector<float>& inputFeatures) const;

  // Argmax function to convert predictions to one-hot-encoding
  template <typename T, typename A>
  float arg_max(std::vector<T, A> const& vec) const {
    return static_cast<float>(std::distance(vec.begin(), std::max_element(vec.begin(), vec.end())));
  }
};

class MLHitPredictor : public OnnxRuntimeBase {
  using OnnxRuntimeBase::OnnxRuntimeBase;

 public:
  /// @brief Predict the next-hit volume and layer id
  ///
  /// @param inputFeatures The vector of input features comprising of n hits x,y,z coordinates
  /// normalized such that x,y,z <=|1| as well as the one-hot-encoded volume and layer id prediction
  /// @return The predicted next hit coordinate x,y,z <=|1|
  std::vector<float> PredictHitCoordinate(std::vector<float>& inputFeatures) const;
};

/// Simple single-model hit predictor for the "extrap_simple" architecture.
///
/// Takes a window of (windowSize-1) hit coordinates (normalized x,y,z)
/// as a flat vector and predicts the next hit's normalized (x,y,z).
/// The ONNX model is expected to have input shape (batch, windowSize-1, 3)
/// and output shape (batch, 3).
class MLSimpleHitPredictor : public OnnxRuntimeBase {
  using OnnxRuntimeBase::OnnxRuntimeBase;

 public:
  /// @brief Predict the next hit coordinate from a window of previous hits
  ///
  /// @param windowCoords Flat vector of (windowSize-1)*3 normalized coordinates
  ///        arranged as [x0,y0,z0, x1,y1,z1, ..., xN,yN,zN]
  /// @return The predicted next hit coordinate {x,y,z} (normalized)
  std::vector<float> predictNextHit(std::vector<float>& windowCoords) const;
};

/// @}
}  // namespace ActsPlugins
