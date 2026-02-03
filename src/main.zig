const std = @import("std");

const WEIGHTS_FILE_1 = "C:\\Users\\Simon\\Desktop\\ZML\\hello-world\\weights1.safetensors";
const WEIGHTS_FILE_2 = "C:\\Users\\Simon\\Desktop\\ZML\\hello-world\\weights2.safetensors";
const WEIGHTS_FILE_3 = "C:\\Users\\Simon\\Desktop\\ZML\\hello-world\\weights3.safetensors";

// size of a data block in native (FP32) and quantized (MXFP4) format
const N_BLOCK: usize = 32;
const Q_BLOCK: usize = 16; 

// for benchmarking, the TensorReader has 3 modes for reading quantized tensors
const BASE_READ = 0; // read only, no weights are computed
const LOOP_READ = 1; // read and compute weights with basic loops
const SIMD_READ = 2; // read and compute weights block by block with @Vector and SIMD
const READ_MODE = SIMD_READ;

const TensorInfo = struct {
    name: []const u8,
    dtype: []const u8,
    shape: []const usize,
    offset_start: usize,
    offset_end: usize,
    pub fn print(self: TensorInfo, id: usize) void {
        std.debug.print("Tensor {d}\n", .{id});
        std.debug.print("   name {s}\n", .{self.name});
        std.debug.print("   type {s}\n", .{self.dtype});
        std.debug.print("   shape {any}\n", .{self.shape});
        std.debug.print("   offsets {d} {d}\n", .{self.offset_start, self.offset_end});
    }
    pub fn deinit(self: TensorInfo, allocator: std.mem.Allocator) void {
        allocator.free(self.name);
        allocator.free(self.dtype);
        allocator.free(self.shape);
    }
};

const TensorReader = struct {
    allocator: std.mem.Allocator,
    
    tensors: std.ArrayList(TensorInfo),
    file: std.fs.File,
    nb_read: usize,
    bytes_buffer: []u8,
    scaling_buffer: []u8,
    
    timer: std.time.Timer,
    bf16_read_time: u64,
    mxfp4_read_time: u64,
    
    pub fn init(fpath: []const u8, allocator: std.mem.Allocator) !TensorReader {
        return .{
            .allocator = allocator,
            .tensors = .empty,
            .file = try std.fs.cwd().openFile(fpath, .{}),
            .nb_read = 0,
            .bytes_buffer = undefined,
            .scaling_buffer = undefined,
            .timer = try std.time.Timer.start(),
            .bf16_read_time = 0,
            .mxfp4_read_time = 0,
        };
    }
    
    pub fn readInfos(self: *TensorReader) !void {
        // read header size
        var header_size_buffer: [8]u8 = undefined;
        const read1: usize = try self.file.read(header_size_buffer[0..]);
        std.debug.print("Read {d} bytes\n", .{read1});
        if (read1 != 8) {
            std.debug.print("ERROR: couldn't read header size\n", .{});
        }
        const header_size = std.mem.readInt(u64, &header_size_buffer, std.builtin.Endian.little);
        std.debug.print("Header size is {d}\n", .{header_size});
        
        // read header
        const header_buffer = try self.allocator.alloc(u8, header_size);
        defer self.allocator.free(header_buffer);
        const read2: usize = try self.file.read(header_buffer[0..]);
        std.debug.print("Read {d} bytes\n", .{read2});
        if (read2 != header_size) {
            std.debug.print("ERROR: couldn't read header\n", .{});
        }
        
        // parse header and fill tensors array
        const parsed = try std.json.parseFromSlice(std.json.Value, self.allocator, header_buffer, .{});
        defer parsed.deinit();
        const max_dims: usize = 8;
        var max_bytes: usize = 0;
        var max_u8_bytes: usize = 0;
        var dimensions_buffer: [max_dims]usize = .{0,0,0,0,0,0,0,0};
        var iter = parsed.value.object.iterator();
        while (iter.next()) |entry| {
            const key = entry.key_ptr.*;
            const val = entry.value_ptr.*;
            const dtype = val.object.get("dtype").?.string;
            const shape = val.object.get("shape").?.array;
            const data_offsets = val.object.get("data_offsets").?.array;
            const nb_dimensions = shape.items.len;
            if (nb_dimensions >= max_dims) {
                std.debug.print("ERROR: some tensor has too many dimensions\n", .{});
            }
            var nb_elements: usize = 1;
            for (0..nb_dimensions) |j| {
                dimensions_buffer[j] = @intCast(shape.items[j].integer);
                nb_elements *= dimensions_buffer[j];
            }
            const dimensions = dimensions_buffer[0..nb_dimensions];
            const offset_1: usize = @intCast(data_offsets.items[0].integer);
            const offset_2: usize = @intCast(data_offsets.items[1].integer);
            const tensor: TensorInfo = .{
                .name = try self.allocator.dupe(u8, key),
                .dtype = try self.allocator.dupe(u8, dtype),
                .shape = try self.allocator.dupe(usize, dimensions[0..nb_dimensions]),
                .offset_start = offset_1,
                .offset_end = offset_2,
            };
            try self.tensors.append(self.allocator, tensor);
            const bytes = offset_2 - offset_1;
            if (bytes > max_bytes) max_bytes = bytes;
            if (bytes > max_u8_bytes and std.mem.eql(u8, dtype, "U8")) max_u8_bytes = bytes;
        }
        std.debug.print("Read {d} tensors\n", .{self.tensors.items.len});
        //for (self.tensors.items, 0..) |item, i| { item.print(i); }
        self.bytes_buffer = try self.allocator.alloc(u8, max_bytes);
        self.scaling_buffer = try self.allocator.alloc(u8, max_u8_bytes / Q_BLOCK);
        std.debug.print("Reader initialized\n", .{});
    }
    
    pub fn maxTensorWeights(self: *TensorReader) usize {
        var max_weights: usize = 0;
        for (self.tensors.items, 0..self.tensors.items.len) |tensor, _| {
            const nb_bytes: usize = tensor.offset_end - tensor.offset_start;
            var nb_weights: usize = 0;
            if (std.mem.eql(u8, tensor.dtype, "U8")) {
                nb_weights = 2 * nb_bytes;
            } else if (std.mem.eql(u8, tensor.dtype, "BF16")) {
                nb_weights = nb_bytes / 2;
            } else {
                std.debug.print("ERROR: unknown tensor type\n", .{});
            }
            if (nb_weights > max_weights) max_weights = nb_weights;
        }
        return max_weights;
    }
    
    pub fn totalBytesOfType(self: *TensorReader, dtype: []const u8) usize {
        var count: usize = 0;
        for (self.tensors.items, 0..self.tensors.items.len) |tensor, _| {
            if (std.mem.eql(u8, tensor.dtype, dtype)) {
                count += tensor.offset_end - tensor.offset_start;
            }
        }
        return count;
    }
    
    pub fn currentBytes(self: *TensorReader) usize {
        const current_tensor = self.tensors.items[self.nb_read];
        return current_tensor.offset_end - current_tensor.offset_start;
    }
    
    pub fn done(self: *TensorReader) bool {
        return self.nb_read == self.tensors.items.len;
    }
    
    pub fn showNextTensor(self: *TensorReader) void {
        self.tensors.items[self.nb_read].print(self.nb_read);
    }
    
    pub fn readTensor(self: *TensorReader, float_buffer: []f32) !usize {
        if (std.mem.eql(u8, self.tensors.items[self.nb_read].dtype, "U8")) {
            if (READ_MODE == SIMD_READ) {
                return self.readMXFP4TensorSimd(float_buffer);
            } else {
                return self.readMXFP4TensorLoop(float_buffer);
            }
        } else {
            return self.readBF16Tensor(float_buffer);
        }
    }
    
    pub fn readBF16Tensor(self: *TensorReader, float_buffer: []f32) !usize {
        self.timer.reset();
        const tensor_bytes: usize = self.currentBytes();
        if (self.bytes_buffer.len < tensor_bytes) {
            std.debug.print("ERROR: internal bytes buffer too small\n", .{});
        }
        if (tensor_bytes % 2 != 0) {
            std.debug.print("ERROR: BF16 tensor should have an even byte count\n", .{});
        }
        const bytes_read: usize = try self.file.read(self.bytes_buffer[0..tensor_bytes]);
        self.convertBF16(float_buffer);
        self.bf16_read_time += self.timer.read();
        self.nb_read += 1;
        const weights_read = bytes_read / 2;
        return weights_read;
    }
    
    pub fn convertBF16(self: *TensorReader, float_buffer: []f32) void {
        // NOTE: see note on SIMD not implemented
        const tensor_bytes: usize = self.currentBytes();
        const nb_weights = tensor_bytes / 2;
        // FP32 : 1 signbit 8 bit expo 23 bits mantissa
        // BF16 : 1 signbit 8 bit expo  7 bits mantissa
        // can convert BF16 into FP32 by adding 16 zeroes to the right
        for (0..nb_weights) |i| {
            // group bytes
            const b1: u16 = @intCast(self.bytes_buffer[2*i]);
            const b2: u16 = @intCast(self.bytes_buffer[2*i+1]);
            const grouped_bits: u16 = (b1 << 8) | b2;
            // extend by adding zeroes to the right
            const extended_bits: u32 = @intCast(grouped_bits);
            const shifted_bits: u32 = extended_bits << 16;
            const float_value: f32 = @bitCast(shifted_bits);
            float_buffer[i] = float_value;
        }
    }
    
    pub fn readMXFP4TensorLoop(self: *TensorReader, float_buffer: []f32) !usize {
        self.timer.reset();
        // read and convert FP4 to FP32
        const tensor_bytes: usize = self.currentBytes();
        if (self.bytes_buffer.len < tensor_bytes) {
            std.debug.print("ERROR: internal bytes buffer too small\n", .{});
        }
        const bytes_read_weights: usize = try self.file.read(self.bytes_buffer[0..tensor_bytes]);
        self.convertMXFP4(float_buffer);
        self.nb_read += 1;
        // apply scaling
        if (self.done()) {
            std.debug.print("ERROR: MXFP4 tensor not followed by its scaling tensor\n", .{});
        }
        if (!std.mem.eql(u8, self.tensors.items[self.nb_read].dtype, "U8")) {
            std.debug.print("ERROR: MXFP4 scaling tensor not in U8\n", .{});
        }
        const scaling_bytes: usize = self.currentBytes();
        if (self.scaling_buffer.len < scaling_bytes) {
            std.debug.print("ERROR: internal scaling buffer too small\n", .{});
        }
        const bytes_read_scale = try self.file.read(self.scaling_buffer[0..scaling_bytes]);
        self.applyMXFP4Scaling(float_buffer, tensor_bytes);
        self.nb_read += 1;
        // done
        self.mxfp4_read_time += self.timer.read();
        const weights_read = bytes_read_weights * 2 + bytes_read_scale;
        return weights_read;
    }
    
    pub fn convertMXFP4(self: *TensorReader, float_buffer: []f32) void {
        if (READ_MODE == BASE_READ) {
            float_buffer[0] = 0.0;
            return;
        }
        const tensor_bytes: usize = self.currentBytes();
        for (0..tensor_bytes) |i| {
            const quant_byte: u8 = self.bytes_buffer[i];
            const q1: u8 = quant_byte >> 4;
            const q2: u8 = (quant_byte << 4) >> 4;
            float_buffer[2*i] = retreiveE2M1(q1);
            float_buffer[2*i+1] = retreiveE2M1(q2);
        }
    }
    
    pub fn applyMXFP4Scaling(self: *TensorReader, float_buffer: []f32, tensor_bytes: usize) void {
        if (READ_MODE == BASE_READ) {
            float_buffer[0] = 0.0;
            return;
        }
        // float_buffer = dim1 x ... x dimk x 32 tensor
        // scaling_buffer = dim1 x ... x dimk tensor
		const scaling_bytes = self.currentBytes();
        if (scaling_bytes * Q_BLOCK != tensor_bytes) {
            std.debug.print("ERROR: weights aren't stored in chuncks of 32\n", .{});
        }
        for (0..scaling_bytes) |block| {
            const scale_expo: i16 = @intCast(self.scaling_buffer[block]);
			const one: f32 = 1.0;
            const scale_factor: f32 = std.math.scalbn(one, scale_expo - 127);
            const block_start: usize = block * N_BLOCK;
            for (0..N_BLOCK) |elem| {
                float_buffer[block_start + elem] *= scale_factor;
            }
        }
    }
    
    pub fn readMXFP4TensorSimd(self: *TensorReader, float_buffer: []f32) !usize {
        self.timer.reset();
        // read tensors bytes
        const tensor_bytes: usize = self.currentBytes();
        if (self.bytes_buffer.len < tensor_bytes) {
            std.debug.print("ERROR: internal bytes buffer too small\n", .{});
        }
        const bytes_read_weights: usize = try self.file.read(self.bytes_buffer[0..tensor_bytes]);
        self.nb_read += 1;
        // read scaling bytes
        if (self.done()) {
            std.debug.print("ERROR: MXFP4 tensor not followed by its scaling tensor\n", .{});
        }
        if (!std.mem.eql(u8, self.tensors.items[self.nb_read].dtype, "U8")) {
            std.debug.print("ERROR: MXFP4 scaling tensor not in U8\n", .{});
        }
        const scaling_bytes: usize = self.currentBytes();
        if (self.scaling_buffer.len < scaling_bytes) {
            std.debug.print("ERROR: internal scaling buffer too small\n", .{});
        }
        const bytes_read_scale = try self.file.read(self.scaling_buffer[0..scaling_bytes]);
        self.nb_read += 1;
        // dequantize block by block
        const nb_blocks = scaling_bytes;
        var dequantized: [N_BLOCK]f32 = undefined;
        var start_byte: usize = 0;
        var start_float: usize = 0;
		// NOTE: see note on parallelization
        for (0..nb_blocks) |i| {
			const end_float = start_float + N_BLOCK;
            const quantized: [Q_BLOCK]u8 = self.bytes_buffer[start_byte..][0..Q_BLOCK].*;
            dequantize(quantized, self.scaling_buffer[i], &dequantized);
            // NOTE: see unnecessary memory copies
            @memcpy(float_buffer[start_float..end_float], dequantized[0..]);
            start_byte += Q_BLOCK;
            start_float += N_BLOCK;
        }
        // done
        self.mxfp4_read_time += self.timer.read();
        return bytes_read_weights * 2 + bytes_read_scale;
    }
    
    pub fn deinit(self: *TensorReader) void {
        self.allocator.free(self.bytes_buffer);
        self.allocator.free(self.scaling_buffer);
        for (self.tensors.items, 0..self.tensors.items.len) |item, _| {
           item.deinit(self.allocator);
        }
        self.tensors.deinit(self.allocator);
        self.file.close();
    }
    
    pub fn checkEof(self: *TensorReader) !void {
        const bytes_read: usize = try self.file.read(self.bytes_buffer[0..]);
        if (bytes_read == 0) {
            std.debug.print("Reached end of file :)\n", .{});
        } else {
            std.debug.print("ERROR: read {d} bytes too many\n", .{bytes_read});
        }
    }
};

pub fn quantize(native: [N_BLOCK]f32, quantized: *[Q_BLOCK]u8) u8 {
    // NOTE: see note on SIMD not implemented
    // compute the scaling
    var max_data: f32 = 0.0;
    for (0..N_BLOCK) |i| {
        const t = @abs(native[i]);
        if (t > max_data) max_data = t;
    }
    var scaling: f32 = std.math.ceil(std.math.log2(max_data / 6.0));
	if (scaling < -127.0) scaling = -127.0;
	if (scaling > 127.0) scaling = 127.0;
    const scaling_i16: i16 = @intFromFloat(scaling);
	const one: f32 = 1.0;
    const scale_factor: f32 = std.math.scalbn(one, scaling_i16);
	const scaling_u8: u8 = @intCast(scaling_i16 + 127);
    
    // compute the quantized values
    for (0..Q_BLOCK) |i| {
        const t1: f32 = native[2*i] / scale_factor;
        const t2: f32 = native[2*i+1] / scale_factor;
        const k1: u8 = projectE2M1(t1);
        const k2: u8 = projectE2M1(t2);
        // we have 0000abcd and 0000efgh to transform into abcdefgh
        const quantized_byte: u8 = (k1 << 4) | k2;
        quantized[i] = quantized_byte;
    }
    return scaling_u8;
}

pub fn projectE2M1(t: f32) u8 {
    // projects t to nearest value in the set of representable numbers :
    // +/-{0.0,0.5,1.0,1.5,2.0,3.0,4.0,6.0}
    // returns an unsigned integer of size 8 having the same bits as
    // the corresponding E2M1 reprensentation of the projected number,
    // all stored in the last 4 bits
    if (-0.25 <= t and t <= 0.25) { return 0; }//"0000";
    else if (0.25 < t and t <= 0.75) { return 1; }//"0001";
    else if (0.75 < t and t <= 1.25) { return 2; }//"0010";
    else if (1.25 < t and t <= 1.75) { return 3; }//"0011";
    else if (1.75 < t and t <= 2.5) { return 4; }//"0100";
    else if (2.5 < t and t <= 3.5) { return 5; }//"0101";
    else if (3.5 < t and t <= 5.0) { return 6; }//"0110";
    else if (5.0 < t) { return 7; }//"0111";
    else if (t >= -0.75) { return 9; }//"1001";
    else if (t >= -1.25) { return 10; }//"1010";
    else if (t >= -1.75) { return 11; }//"1011";
    else if (t >= -2.5) { return 12; }//"1100";
    else if (t >= -3.5) { return 13; }//"1101";
    else if (t >= -5.0) { return 14; }//"1110";
    else { return 15; }//"1111";
    // NOTE: I haven't been able to find a rouding policy for tie breaks, eg:
    //       it is not clear if 0.25 should be quantized to 0 or to 0.5
    // Since the weights are the result of a gradient descent, it is however
    // quite unlikely that their value result exactly - to the last bit - in a tie.
    // These cases should then happen quite rarely.
}

pub fn dequantize(quantized: [Q_BLOCK]u8, scaling: u8, native: *[N_BLOCK]f32) void {
    // generate a vector containing one FP4 number stored on each byte
    var v1: @Vector(Q_BLOCK, u8) = quantized;
    var v2: @Vector(Q_BLOCK, u8) = quantized;
    v1 = v1 >> @splat(4);
    v2 = (v2 << @splat(4)) >> @splat(4);
    const v1v2 = [2]@Vector(Q_BLOCK, u8){v1, v2};
    const v_fp4 = std.simd.interlace(v1v2);
    
    // extract sign and unsigned value
    // from 0000SE2E1M to {0000000S, 00000E2E1M}
	const v_sign = v_fp4 >> @splat(3);
	const v_mask: @Vector(N_BLOCK, u8) = @splat(0b00000111);
	const v_unsigned = v_fp4 & v_mask;
	
	// It is convenient, to avoid decimal numbers, to compute twice the value of the FP4
	// number, and scale it later with only half the scaling. This allows to do a lot of
	// the computations on 8 bits integers.
	// to evaluate 00000E2E1M, we could use the formula
    //     M/2                       if E2E1 == 0
    //     2^(E2E1 - 1) * (1 + M/2)  if E2E1 != 0
	// and use tricks on bits to perform these operations as fast as possible.
	// I found that using an affine by part transformation was faster :
	// if x = 00000E2E1M, the value of (twice) the FP4 number is x + (x > 4) + (x > 5) + 3 * (x > 6).
	// Division by small integers is likely optimized by the compiler, since using tricks
	// to transorm them to additions and bit shifts was a bit slower.
	const v_1: @Vector(N_BLOCK, u8) = @splat(1);
	const v_3: @Vector(N_BLOCK, u8) = @splat(3);
	const v_5: @Vector(N_BLOCK, u8) = @splat(5);
	const v_6: @Vector(N_BLOCK, u8) = @splat(6);
	const v_7: @Vector(N_BLOCK, u8) = @splat(7);
	const v_8: @Vector(N_BLOCK, u8) = @splat(8);
	const v_twice = v_unsigned + v_unsigned / v_5 + v_unsigned / v_6 + (v_unsigned / v_7) * v_3;
	
    // to apply sign, convert from uint to int : since >= 0 and small, bit representation is the same
    const v_twice_int: @Vector(N_BLOCK, i8) = @bitCast(v_twice);
	// transform v_sign = {00000000,00000001} into v_sign_int = {00000000, 11111111},
	// so that multiplication by v_sign_int reduces to a bitwise and.
    const v_sign_int: @Vector(N_BLOCK, i8) = @bitCast(v_sign <<| v_8);
	const v_twice_signed = v_twice_int - ((v_twice_int & v_sign_int) << v_1);
	
    // convert to fp32 and apply scaling
    // NOTE: see note about SIMD casting
	var v_float: @Vector(N_BLOCK, f32) = @floatFromInt(v_twice_signed);
    const one: f32 = 1.0;
	const scaling_i16: i16 = @intCast(scaling);
    // NOTE: see note about ldexp symbol
    const scaling_factor: f32 = std.math.scalbn(one, scaling_i16 - 127);
    v_float *= @splat(scaling_factor / 2);
    // NOTE: see note about memory copies
    native[0..N_BLOCK].* = v_float;
}

pub fn retreiveE2M1(k: u8) f32 {
    // returns the floating point value of a FP4 number stored in the last 4 bits of k
    return switch (k) {
        0b0000 => 0.0,
        0b0001 => 0.5,
        0b0010 => 1.0,
        0b0011 => 1.5,
        0b0100 => 2.0,
        0b0101 => 3.0,
        0b0110 => 4.0,
        0b0111 => 6.0,
        0b1000 => -0.0,
        0b1001 => -0.5,
        0b1010 => -1.0,
        0b1011 => -1.5,
        0b1100 => -2.0,
        0b1101 => -3.0,
        0b1110 => -4.0,
        0b1111 => -6.0,
        else => blk: {
            std.debug.print("ERROR: wrong FP4 representation {d}\n", .{k});
            break :blk 0.0;
        },
    };
}

pub fn testDequantize() void {
    // this function dequantizes each FP4 representable to display and check computations
    const quantized_data: [Q_BLOCK]u8 = .{
        0b0000,0b0001,0b0010,0b0011,
        0b0100,0b0101,0b0110,0b0111,
        0b1000,0b1001,0b1010,0b1011,
        0b1100,0b1101,0b1110,0b1111
    };
    const scaling: u8 = 127;
    var dequantized_data: [N_BLOCK]f32 = undefined;
    dequantize(quantized_data, scaling, &dequantized_data);
    std.debug.print("Dequantized data {any}\n", .{dequantized_data});
}

pub fn testQuantizeDequantize() void {
    // this functions, and the quantize/dequantize test use data obtained from this example :
    // https://www.kapilsharma.dev/mxfp4/
    // to display and check the computations on one example of real data
    const native_data: [N_BLOCK]f32 = .{
         250.50,-125.25,  75.75, 400.00,
         120.20, -80.80, 310.10,-230.30,
          90.90, 520.20,-170.70, 280.80,
         -40.40, 160.60,-350.50,-470.70,
          250.50,-125.25,  75.75, 400.00,
         120.20, -80.80, 310.10,-230.30,
          90.90, 520.20,-170.70, 280.80,
         -40.40, 160.60,-350.50,-470.70
    };
    var quantized_data: [Q_BLOCK]u8 = undefined;
    var dequantized_data: [N_BLOCK]f32 = undefined;
    const scaling: u8 = quantize(native_data, &quantized_data);
    dequantize(quantized_data, scaling, &dequantized_data);
    
    std.debug.print("Native data {any}\n", .{native_data});
    std.debug.print("Quantized data {any}\n", .{quantized_data});
    std.debug.print("Scaling {d}\n", .{scaling});
    std.debug.print("Dequantized data {any}\n", .{dequantized_data});
}

pub fn readSafetensorsFile(fpath: []const u8) !void {
    std.debug.print("##### Reading file {s}\n", .{fpath});
    var timer = try std.time.Timer.start();
    
    var gpa = std.heap.GeneralPurposeAllocator(.{}){};
    defer switch (gpa.deinit()) {
        .leak => std.debug.panic("Leaked", .{}),
        .ok => {},
    };
    const allocator = gpa.allocator();

    var reader = try TensorReader.init(fpath, allocator);
    defer reader.deinit();
    try reader.readInfos();
    
    const max_tensor_weights: usize = reader.maxTensorWeights();
    std.debug.print("Max tensor has {d} floats\n", .{max_tensor_weights});
    const weights_buffer = try allocator.alloc(f32, max_tensor_weights);
    defer allocator.free(weights_buffer);
    
    std.debug.print("Init time: {d}ms\n", .{timer.read() / 1000000});
    
    while (!reader.done()) {
        //reader.showNextTensor();
        const read: usize = try reader.readTensor(weights_buffer);
        std.debug.print("Read {d} weigths\n", .{read});
    }
    try reader.checkEof();
    
    std.debug.print("Total time: {d}ms\n", .{timer.read() / 1000000});
	const bf16_bytes = reader.totalBytesOfType("BF16");
	const u8_bytes = reader.totalBytesOfType("U8");
    std.debug.print("Read {d} BF16 bytes in {d}ms\n", .{bf16_bytes, reader.bf16_read_time / 1000000});
    std.debug.print("Read {d} MXFP4 bytes in {d}ms\n", .{u8_bytes, reader.mxfp4_read_time / 1000000});
}

pub fn main() !void {
	const simd_factor_u8 = std.simd.suggestVectorLength(u8);
	const simd_factor_u32 = std.simd.suggestVectorLength(u32);
	const simd_factor_f32 = std.simd.suggestVectorLength(f32);
	std.debug.print("Suggested SIMD buffer for  u8 computations: {?d}\n", .{simd_factor_u8});
	std.debug.print("Suggested SIMD buffer for u32 computations: {?d}\n", .{simd_factor_u32});
	std.debug.print("Suggested SIMD buffer for f32 computations: {?d}\n", .{simd_factor_f32});
	
    testQuantizeDequantize();
    try readSafetensorsFile(WEIGHTS_FILE_1);
    try readSafetensorsFile(WEIGHTS_FILE_2);
    try readSafetensorsFile(WEIGHTS_FILE_3);
}

test "dequantize first halfbyte" {
    // tries to dequantize each FP4 representable number stored in the first half of a byte
    const quantized_data: [Q_BLOCK]u8 = .{
        0b00000000,0b00010000,0b00100000,0b00110000,
        0b01000000,0b01010000,0b01100000,0b01110000,
        0b10000000,0b10010000,0b10100000,0b10110000,
        0b11000000,0b11010000,0b11100000,0b11110000
    };
    const scaling: u8 = 127;
    var dequantized_data: [N_BLOCK]f32 = undefined;
    dequantize(quantized_data, scaling, &dequantized_data);
    const expected_data: [Q_BLOCK]f32 = .{
        0.0,0.5,1.0,1.5,2.0,3.0,4.0,6.0,-0.0,-0.5,-1.0,-1.5,-2.0,-3.0,-4.0,-6.0
    };
    for (0..Q_BLOCK) |i| {
        try std.testing.expect(dequantized_data[2*i] == expected_data[i]);
        try std.testing.expect(dequantized_data[2*i+1] == 0.0);
    }
}

test "dequantize second halfbyte" {
    // tries to dequantize each FP4 representable number stored in the second half of a byte
    const quantized_data: [Q_BLOCK]u8 = .{
        0b00000000,0b00000001,0b00000010,0b00000011,
        0b00000100,0b00000101,0b00000110,0b00000111,
        0b00001000,0b00001001,0b00001010,0b00001011,
        0b00001100,0b00001101,0b00001110,0b00001111
    };
    const scaling: u8 = 127;
    var dequantized_data: [N_BLOCK]f32 = undefined;
    dequantize(quantized_data, scaling, &dequantized_data);
    const expected_data: [Q_BLOCK]f32 = .{
        0.0,0.5,1.0,1.5,2.0,3.0,4.0,6.0,-0.0,-0.5,-1.0,-1.5,-2.0,-3.0,-4.0,-6.0
    };
    for (0..Q_BLOCK) |i| {
        try std.testing.expect(dequantized_data[2*i] == 0.0);
        try std.testing.expect(dequantized_data[2*i+1] == expected_data[i]);
    }
}

test "dequantize full byte" {
    // tries to dequantize each FP4 representable number when stored twice in a byte
    const quantized_data: [Q_BLOCK]u8 = .{
        0b00000000,0b00010001,0b00100010,0b00110011,
        0b01000100,0b01010101,0b01100110,0b01110111,
        0b10001000,0b10011001,0b10101010,0b10111011,
        0b11001100,0b11011101,0b11101110,0b11111111
    };
    const scaling: u8 = 127;
    var dequantized_data: [N_BLOCK]f32 = undefined;
    dequantize(quantized_data, scaling, &dequantized_data);
    const expected_data: [Q_BLOCK]f32 = .{
        0.0,0.5,1.0,1.5,2.0,3.0,4.0,6.0,-0.0,-0.5,-1.0,-1.5,-2.0,-3.0,-4.0,-6.0
    };
    for (0..Q_BLOCK) |i| {
        try std.testing.expect(dequantized_data[2*i] == expected_data[i]);
        try std.testing.expect(dequantized_data[2*i+1] == expected_data[i]);
    }
}

test "quantize_dequantize" {
    // this test, and the testQuantizeDequantize function use data obtained from this example :
    // https://www.kapilsharma.dev/mxfp4/
    // to display and check the computations on one example of real data
    const native_data: [N_BLOCK]f32 = .{
         250.50,-125.25,  75.75, 400.00,
         120.20, -80.80, 310.10,-230.30,
          90.90, 520.20,-170.70, 280.80,
         -40.40, 160.60,-350.50,-470.70,
         250.50,-125.25,  75.75, 400.00,
         120.20, -80.80, 310.10,-230.30,
          90.90, 520.20,-170.70, 280.80,
         -40.40, 160.60,-350.50,-470.70
    };
    var quantized_data: [Q_BLOCK]u8 = undefined;
    var dequantized_data: [N_BLOCK]f32 = undefined;
    const scaling: u8 = quantize(native_data, &quantized_data);
    dequantize(quantized_data, scaling, &dequantized_data);
    const expected_data: [N_BLOCK]f32 = .{
         256.00,-128.00,  64.00, 384.00,
         128.00, -64.00, 256.00,-256.00,
          64.00, 512.00,-192.00, 256.00,
         -64.00, 192.00,-384.00,-512.00,
         256.00,-128.00,  64.00, 384.00,
         128.00, -64.00, 256.00,-256.00,
          64.00, 512.00,-192.00, 256.00,
         -64.00, 192.00,-384.00,-512.00
    };
    try std.testing.expect(scaling == 134);
    for (0..N_BLOCK) |i| {
        try std.testing.expect(expected_data[i] == dequantized_data[i]);
    }
}