CXX ?= g++
CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra -Werror
LDFLAGS ?= -ldl -lEGL -lGL -lGLX -lX11

all: atv2_oracle

SRCS := atv2_oracle.cpp oracle_gl.cpp oracle_frame_dump.cpp oracle_state.cpp
HDRS := libretro_minimal.h oracle_gl.hpp oracle_frame_dump.hpp oracle_state.hpp

atv2_oracle: $(SRCS) $(HDRS)
	$(CXX) $(CXXFLAGS) -o $@ $(SRCS) $(LDFLAGS)

clean:
	rm -f atv2_oracle

.PHONY: all clean
