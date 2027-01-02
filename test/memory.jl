# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright the Vortex contributors

function offer_memory(writer, start)
    return VortexStreams.acquire!(writer; wait = false) do batch
        fill!(batch.image, 0)
        for i in 1:2
            batch.timestamp[i] = start + i - 1
            batch.id[i] = start + i - 1
            batch.image[2, 3, i] = start + i
        end
    end
end

function latest_memory(reader)
    last_row = last(VortexStreams.refresh!(reader))
    rows = VortexStreams.time_range(reader, last_row - 1, last_row + 1)
    return VortexStreams.read(reader, rows) do batch
        (batch.timestamp[1], batch.id[2], batch.image[2][2, 3])
    end
end

@testset "Volatile feed projections" begin
    VS = VortexStreams
    fields = (:timestamp, :id, :image)
    columns = (; id = UInt16, image = (UInt16, 2, 3))
    for shared in (false, true)
        feed = VS.MemoryFeed(columns; blocks = 2, block_rows = 2, shared,
                             bit_width = (; image = 12))
        saved = Ref{IOStream}()
        counts = VS.record(feed; slots = 4) do writer, h
            if shared
                saved[] = VS.memfd(h)
            else
                @test_throws Vortex.VortexError VS.memfd(h)
            end
            VS.project(h, fields; batch_rows = 4) do reader
                @test isempty(VS.refresh!(reader))
                @test offer_memory(writer, 1)
                @test iszero(@allocated offer_memory(writer, 3))
                @test timedwait(() -> VS.progress(writer).published == 4, 5) == :ok
                @test latest_memory(reader) == (3, 4, 5)
                @test iszero(@allocated latest_memory(reader))
                stale = VS.read(reader, 1:2) do batch
                    @test_throws ArgumentError VS.refresh!(reader)
                    batch.id
                end
                @test_throws ArgumentError stale[1]
                @test offer_memory(writer, 5)
                @test timedwait(() -> VS.progress(writer).published == 6, 5) == :ok
                @test VS.read(identity, reader, 1:2) === nothing
                @test VS.refresh!(reader) == 3:6
                @test latest_memory(reader) == (5, 6, 7)
            end
        end
        @test counts.accepted == counts.published == 6
        @test counts.written == counts.durable == counts.rejected == 0
        if shared
            try
                VS.history(feed, saved[]) do h
                    VS.project(h, fields; batch_rows = 2) do reader
                        @test latest_memory(reader) == (5, 6, 7)
                    end
                end
            finally
                close(saved[])
            end
        end
    end
    for blocks in (0, 2)
        mktempdir(ENV["VORTEX_TEST_URING_DIR"]) do root
            feed = VS.create_table(VS.create(root), :camera; columns...)
            VS.record(feed; block_rows = 2, rows_per_file = 8, live_blocks = 1,
                      history_blocks = blocks, direct_io = false) do writer
                VS.history(feed) do h
                    VS.project(h, fields; batch_rows = 2) do reader
                        @test isempty(VS.refresh!(reader))
                        @test offer_memory(writer, 1)
                        @test timedwait(() -> VS.refresh!(reader) == 1:2, 5) == :ok
                        @test latest_memory(reader) == (1, 2, 3)
                        @test VS.progress(writer).durable == 0
                    end
                end
            end
        end
    end
end
