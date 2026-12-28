"""File revisions used to bind inspection and local indexes to their inputs."""
import os
from hashlib import sha256


def revision(path):
    with path.open('rb') as stream:
        stat=os.fstat(stream.fileno())
        if os.name=='nt':
            import ctypes
            import msvcrt
            # FILE_BASIC_INFO.ChangeTime tracks writes even when LastWriteTime is restored.
            # The last 8 bytes hold DWORD attributes and alignment padding.
            basic=(ctypes.c_int64*5)()
            handle=ctypes.c_void_p(msvcrt.get_osfhandle(stream.fileno()))
            kernel=ctypes.windll.kernel32
            filesystem=ctypes.create_unicode_buffer(32)
            local=kernel.GetDriveTypeW(str(path.resolve().anchor))==3
            known=local and kernel.GetVolumeInformationByHandleW(handle,None,0,None,None,None,filesystem,len(filesystem))
            if (known and filesystem.value in {'NTFS','ReFS'} and
                    kernel.GetFileInformationByHandleEx(handle,0,ctypes.byref(basic),ctypes.sizeof(basic)) and basic[3]):
                return (stat.st_size,stat.st_mtime_ns,stat.st_dev,stat.st_ino,basic[3])
        digest=sha256()
        while chunk:=stream.read(1024*1024):
            digest.update(chunk)
        return (stat.st_size,stat.st_mtime_ns,stat.st_dev,stat.st_ino,digest.hexdigest())
