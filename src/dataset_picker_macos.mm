#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#pragma clang diagnostic ignored "-Wmissing-method-return-type"
#import <AppKit/NSOpenPanel.h>
#import <Foundation/NSURL.h>
#pragma clang diagnostic pop
#include <filesystem>
#include <string>

namespace studio {

std::filesystem::path BrowseForDataset(bool folder,std::string& error) {
  @autoreleasepool {
    auto* panel=[NSOpenPanel openPanel];
    if(!panel) {
      error="Could not open Finder. Paste the path or drop the input here.";
      return {};
    }
    panel.canChooseDirectories=folder;
    panel.canChooseFiles=!folder;
    panel.allowsMultipleSelection=NO;
    panel.prompt=@"Open";
    if([panel runModal]!=NSModalResponseOK)return {};
    const char* path=panel.URL.fileSystemRepresentation;
    if(path)return std::filesystem::path(path);
    error="Could not read the selected path.";
    return {};
  }
}

} // namespace studio
