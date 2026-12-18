#!/bin/sh
rm std.output
./run.sh >> std.output 2>> std.output; cat std.output | msmtp riley787cmplex@gmail.com
poweroff
