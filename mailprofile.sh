#/bin/sh
rm std.output
./profile.sh >> std.output 2>> std.output; cat std.output | msmtp riley787cmplex@gmail.com
