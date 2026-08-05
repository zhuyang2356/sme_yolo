#pragma once

#include "common.h"
#include "NvInfer.h"
#include <iostream>
#include <sstream>

class TRTLogger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING) {
            std::cerr << "[TRT][" << severityString(severity) << "] " << msg << std::endl;
        }
    }

private:
    const char* severityString(Severity s) {
        switch (s) {
            case Severity::kINTERNAL_ERROR: return "INTERNAL_ERROR";
            case Severity::kERROR:          return "ERROR";
            case Severity::kWARNING:        return "WARNING";
            case Severity::kINFO:           return "INFO";
            case Severity::kVERBOSE:        return "VERBOSE";
            default:                        return "UNKNOWN";
        }
    }
};

// Singleton logger instance — defined in logger.cpp
extern TRTLogger gTRTLogger;
inline nvinfer1::ILogger& getTRTLogger() { return gTRTLogger; }
