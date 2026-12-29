// file_camera.cpp —— 离线相机：图片目录 / 视频文件，循环出帧
#include <algorithm>
#include <filesystem>
#include <vector>

#include <opencv2/opencv.hpp>

#include "camera.hpp"

namespace rm {
namespace {

class FileCamera : public Camera {
 public:
  explicit FileCamera(std::string path) : path_(std::move(path)) {}
  ~FileCamera() override { close(); }

  bool open() override {
    namespace fs = std::filesystem;
    if (fs::is_directory(path_)) {
      for (const auto& e : fs::directory_iterator(path_)) {
        if (!e.is_regular_file()) continue;
        const auto ext = e.path().extension().string();
        if (ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp") {
          files_.push_back(e.path().string());
        }
      }
      std::sort(files_.begin(), files_.end());
      if (files_.empty()) {
        std::cerr << "[file_cam] 目录里没有图片：" << path_ << std::endl;
        return false;
      }
      idx_ = 0;
      return true;
    }
    cap_.open(path_);
    if (!cap_.isOpened()) {
      std::cerr << "[file_cam] 打不开：" << path_ << std::endl;
      return false;
    }
    return true;
  }

  bool grab(Frame* out) override {
    if (!files_.empty()) {                       // 图片目录
      const std::string& f = files_[idx_ % files_.size()];
      ++idx_;
      img_ = cv::imread(f, cv::IMREAD_COLOR);
    } else {                                     // 视频文件
      if (!cap_.read(img_) || img_.empty()) {
        cap_.set(cv::CAP_PROP_POS_FRAMES, 0);    // 循环播放
        if (!cap_.read(img_) || img_.empty()) return false;
      }
    }
    if (img_.empty()) return false;
    out->data = img_.data;
    out->width = img_.cols;
    out->height = img_.rows;
    out->step = static_cast<int>(img_.step);
    out->ts_ms = 0;
    return true;
  }

  void close() override {
    if (cap_.isOpened()) cap_.release();
    files_.clear();
  }

  const char* name() const override { return "file"; }

 private:
  std::string path_;
  std::vector<std::string> files_;
  size_t idx_ = 0;
  cv::VideoCapture cap_;
  cv::Mat img_;
};

}  // namespace

std::unique_ptr<Camera> make_file_camera(const std::string& path) {
  return std::make_unique<FileCamera>(path);
}

}  // namespace rm
