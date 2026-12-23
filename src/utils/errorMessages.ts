/**
 * Centralized error classification & Vietnamese user-facing error translation.
 * Ensures raw WebKit / browser DOMException strings like
 * "The object can not be found here." are never surfaced directly to users.
 */

export function isBlobNotFoundError(err: unknown): boolean {
  if (!err) return false;
  if (err instanceof DOMException && err.name === 'NotFoundError') return true;
  const msg = err instanceof Error ? err.message : String(err);
  const name = err instanceof Error ? err.name : '';
  return (
    name === 'NotFoundError' ||
    /the object can not be found here/i.test(msg) ||
    /notfounderror/i.test(msg) ||
    /blob.*not found|file could not be read|failed to read/i.test(msg)
  );
}

export function isQuotaExceededError(err: unknown): boolean {
  if (!err) return false;
  if (err instanceof DOMException && err.name === 'QuotaExceededError') return true;
  const msg = err instanceof Error ? err.message : String(err);
  const name = err instanceof Error ? err.name : '';
  return (
    name === 'QuotaExceededError' ||
    /quota|storage full|disk space|ns_error_dom_quota/i.test(msg)
  );
}

export function isMemoryError(err: unknown): boolean {
  if (!err) return false;
  const msg = err instanceof Error ? err.message : String(err);
  return /out of memory|oom|allocation failed|memory access out of bounds|abort\(/i.test(msg);
}

export function formatVietnameseError(err: unknown, context?: string): string {
  const prefix = context ? `${context}: ` : '';

  if (isBlobNotFoundError(err)) {
    return `${prefix}Không tìm thấy dữ liệu ảnh gốc trong bộ nhớ tạm trình duyệt. Hệ thống đã thử khôi phục từ bản lưu — vui lòng bấm "Thử lại" hoặc nhập lại ảnh.`;
  }

  if (isQuotaExceededError(err)) {
    return `${prefix}Bộ nhớ cục bộ trên thiết bị đã đầy. Hãy xóa bớt tệp xuất cũ trong phần Bộ nhớ Offline rồi thử lại.`;
  }

  if (isMemoryError(err)) {
    return `${prefix}Ảnh quá lớn vượt giới hạn RAM của trình duyệt. Hãy bấm "Giải phóng RAM tạm" trong Cài đặt hoặc thử lại với ảnh nhỏ hơn.`;
  }

  const raw = err instanceof Error ? err.message.trim() : String(err ?? '').trim();
  if (!raw) {
    return `${prefix}Đã xảy ra lỗi không xác định. Vui lòng thử lại.`;
  }

  // Translate common raw English WebKit / DOM errors to clear Vietnamese
  if (/invalidstateerror|cannot be decoded|could not be decoded|decode/i.test(raw) && !/[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]/i.test(raw)) {
    return `${prefix}Tệp ảnh bị lỗi định dạng hoặc chưa tải xong trên Safari. Vui lòng thử lại hoặc chọn ảnh khác.`;
  }

  if (/datacloneerror|could not be cloned/i.test(raw)) {
    return `${prefix}Không thể truyền dữ liệu ảnh sang tiến trình xử lý nền. Vui lòng bấm "Thử lại".`;
  }

  if (/aborterror|the operation was aborted/i.test(raw)) {
    return `${prefix}Tác vụ xử lý đã bị gián đoạn. Vui lòng thử lại.`;
  }

  if (/securityerror|tainted canvas/i.test(raw)) {
    return `${prefix}Trình duyệt chặn truy cập dữ liệu ảnh do giới hạn bảo mật. Vui lòng nhập lại ảnh từ thiết bị.`;
  }

  if (/networkerror|failed to fetch/i.test(raw)) {
    return `${prefix}Không thể tải tài nguyên cần thiết. Vui lòng kiểm tra kết nối mạng hoặc thử lại.`;
  }

  // Already a localized Vietnamese message
  return prefix && !raw.startsWith(context ?? '') ? `${prefix}${raw}` : raw;
}
