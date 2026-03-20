//********************************************************//
// Demo: SIFT Feature Extraction                          //
// Extracts and displays SIFT features from a single image //
//********************************************************//

#include <iostream>
#include <iomanip>
#include <string>
#include <opencv2/core/core.hpp>
#include <opencv2/highgui/highgui.hpp>
#include <opencv2/imgproc/imgproc.hpp>

#include "cudaImage.h"
#include "cudaSift.h"

void DrawKeypoints(cv::Mat &img, SiftData &siftData, cv::Mat &mask = cv::Mat())
{
  SiftPoint *pts = siftData.h_data;
  for (int i = 0; i < siftData.numPts; i++) {
    int x = (int)(pts[i].xpos + 0.5f);
    int y = (int)(pts[i].ypos + 0.5f);
    
    // Check if mask is not empty and if the point is within mask bounds
    if (!mask.empty()) {
      if (x >= 0 && x < mask.cols && y >= 0 && y < mask.rows) {
        // Only draw if mask value is greater than 0
        if (mask.at<uchar>(y, x) <= 127) {
          continue; // Skip this keypoint
        }
      } else {
        continue; // Skip if point is outside mask bounds
      }
    }
    
    float scale = pts[i].scale;
    int r = std::max(2, (int)(scale * 1.41f));
    cv::circle(img, cv::Point(x, y), r, cv::Scalar(0, 255, 0), 1);
    float angle = pts[i].orientation * 3.14159f / 180.0f;
    int dx = (int)(r * cosf(angle));
    int dy = (int)(r * sinf(angle));
    cv::line(img, cv::Point(x, y), cv::Point(x + dx, y + dy), cv::Scalar(0, 0, 255), 1);
  }
}

std::vector<cv::KeyPoint> Convert2CV2(SiftData &siftData, cv::Mat &mask = cv::Mat())
{
  std::vector<cv::KeyPoint> keypoints;
  SiftPoint *pts = siftData.h_data;
  
  for (int i = 0; i < siftData.numPts; i++) {
    int x = (int)(pts[i].xpos + 0.5f);
    int y = (int)(pts[i].ypos + 0.5f);
    
    // Check if mask is not empty and if the point is within mask bounds
    if (!mask.empty()) {
      if (x >= 0 && x < mask.cols && y >= 0 && y < mask.rows) {
        // Only include if mask value is greater than 127
        if (mask.at<uchar>(y, x) <= 127) {
          continue; // Skip this keypoint
        }
      } else {
        continue; // Skip if point is outside mask bounds
      }
    }
    
    float scale = pts[i].scale;
    float angle = pts[i].orientation;
    
    // Convert SiftPoint to cv::KeyPoint
    cv::KeyPoint kp;
    kp.pt.x = pts[i].xpos;
    kp.pt.y = pts[i].ypos;
    kp.size = scale * 2.0f; // cv::KeyPoint size is diameter
    kp.angle = angle;
    kp.response = 1.0f; // Placeholder response value
    kp.octave = 0; // Placeholder octave value
    kp.class_id = -1; // No class ID
    
    keypoints.push_back(kp);
  }
  
  return keypoints;
}

int main(int argc, char **argv)
{
  std::string imagePath = "data/13_116d39e3-2265-4c5f-9cdc-715628847fff.jpg";
  std::string maskPath = "data/13_116d39e3-2265-4c5f-9cdc-715628847fff.jpg.png";
  int devNum = 0;
  float thresh = 3.0f;
  int numOctaves = 5;

  if (argc > 1) imagePath = argv[1];
  if (argc > 2) maskPath = argv[2];
  if (argc > 3) devNum = std::atoi(argv[3]);
  if (argc > 4) thresh = std::atof(argv[4]);
  if (argc > 5) numOctaves = std::atoi(argv[5]);

  // Load image
  cv::Mat origImg = cv::imread(imagePath, cv::IMREAD_GRAYSCALE);
  cv::Mat mask = cv::imread(maskPath, cv::IMREAD_GRAYSCALE);
  
  if (origImg.empty()) {
    std::cerr << "Error: Cannot load image: " << imagePath << std::endl;
    return -1;
  }

  cv::Mat fimg;
  origImg.convertTo(fimg, CV_32FC1);
  int w = fimg.cols;
  int h = fimg.rows;

  std::cout << "=== CUDA SIFT Feature Extraction Demo ===" << std::endl;
  std::cout << "Image: " << imagePath << " (" << w << "x" << h << ")" << std::endl;
  std::cout << "Threshold: " << thresh << ", Octaves: " << numOctaves << std::endl;

  // Initialize CUDA
  InitCuda(devNum);

  // Upload image to GPU
  CudaImage cudaImg;
  cudaImg.Allocate(w, h, iAlignUp(w, 128), false, NULL, (float *)fimg.data);
  cudaImg.Download();

  // Extract SIFT features
  SiftData siftData;
  InitSiftData(siftData, 32768, true, true);
  float initBlur = 1.0f;

  float *memoryTmp = AllocSiftTempMemory(w, h, numOctaves, false);
  ExtractSift(siftData, cudaImg, numOctaves, initBlur, thresh, 0.0f, false, memoryTmp);
  FreeSiftTempMemory(memoryTmp);

  std::cout << "\n=== Results ===" << std::endl;
  std::cout << "Features detected: " << siftData.numPts << std::endl;

  // Print feature statistics
  if (siftData.numPts > 0) {
    float minScale = 1e10f, maxScale = 0.0f;
    float avgScale = 0.0f;
    for (int i = 0; i < siftData.numPts; i++) {
      float s = siftData.h_data[i].scale;
      minScale = std::min(minScale, s);
      maxScale = std::max(maxScale, s);
      avgScale += s;
    }
    avgScale /= siftData.numPts;
    std::cout << "Scale range: [" << std::fixed << std::setprecision(2)
              << minScale << ", " << maxScale << "], avg: " << avgScale << std::endl;
  }

  // Draw keypoints and save
  cv::Mat colorImg;
  cv::cvtColor(origImg, colorImg, cv::COLOR_GRAY2BGR);
  DrawKeypoints(colorImg, siftData, mask);
  cv::imwrite("data/keypoints.png", colorImg);
  std::cout << "Keypoints saved to data/keypoints.png" << std::endl;

  // Print first 10 features
  std::cout << "\nFirst 10 features:" << std::endl;
  std::cout << std::setw(5) << "ID" << std::setw(10) << "X" << std::setw(10) << "Y"
            << std::setw(10) << "Scale" << std::setw(10) << "Orient" << std::endl;
  for (int i = 0; i < std::min(10, siftData.numPts); i++) {
    SiftPoint &pt = siftData.h_data[i];
    std::cout << std::setw(5) << i
              << std::setw(10) << std::fixed << std::setprecision(1) << pt.xpos
              << std::setw(10) << pt.ypos
              << std::setw(10) << std::setprecision(2) << pt.scale
              << std::setw(10) << std::setprecision(1) << pt.orientation << std::endl;
  }

  FreeSiftData(siftData);
  std::cout << "\nDone!" << std::endl;
  return 0;
}