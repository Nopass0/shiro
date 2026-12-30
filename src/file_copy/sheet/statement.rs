//! DOCX разрешён только после выбора каталога и публикации новой книги.
//! Имя всегда одно и то же. Открыть во встроенном просмотре можно только
//! проверенную копию текущего сеанса. Путь не передаётся в браузер.
use super::*;

impl Published {
    /// Только EML того же снимка. Содержимое письма передаётся отдельному
    /// обработчику MIME лишь по нажатию кнопки вложения.
    pub(crate) fn read_mail(&self, stop: &Halt, global: &Halt) -> Result<Vec<u8>, String> {
        if self.original.kind != "eml" || self.original.peer.is_some() {
            return Err(INVALID.into());
        }
        global.check()?;
        let bytes = self.original.read(stop)?;
        global.check()?;
        Ok(bytes)
    }

    /// Ручной выбор файла EML не даёт права на создание отчёта в любом
    /// каталоге. Разрешаем только проверку идентичности уже выведенной книги.
    pub(crate) fn read_mail_book(&self, stop: &Halt, global: &Halt) -> Result<Vec<u8>, String> {
        if self.undo.is_some() {
            return self.read_result(stop, global);
        }
        let path = self.path();
        let _guard = guard_dirs(parent(&path)?)?;
        self.read_mail(stop, global)?;
        let (_, stamp, bytes) = snapshot(&path, stop, OUTPUT_LIMIT as u64)?;
        if stamp != self.book || stamp.file_id == self.original.stamp.file_id {
            return Err(CHANGED.into());
        }
        global.check()?;
        Ok(bytes)
    }

    fn checked_folder(&self, stop: &Halt, global: &Halt) -> Result<(Vec<File>, &Undo), String> {
        stop.check()?;
        global.check()?;
        let receipt = self.undo.as_ref().ok_or(INVALID)?;
        if self.original.batch.is_none()
            || self.original.peer.is_some()
            || receipt.current() != parent(&self.path())?
        {
            return Err(INVALID.into());
        }
        let chain = guard_dirs(receipt.current())?;
        receipt.verify_destination(&chain, stop, global)?;
        self.original.read(stop)?;
        global.check()?;
        Ok((chain, receipt))
    }

    pub(crate) fn read_result(&self, stop: &Halt, global: &Halt) -> Result<Vec<u8>, String> {
        let (_chain, _receipt) = self.checked_folder(stop, global)?;
        let (_, stamp, bytes) = snapshot(&self.path(), stop, OUTPUT_LIMIT as u64)?;
        if stamp != self.book {
            return Err(CHANGED.into());
        }
        global.check()?;
        Ok(bytes)
    }

    pub(crate) fn read_statement(
        &self,
        expected: &[u8],
        stop: &Halt,
        global: &Halt,
    ) -> Result<Vec<u8>, String> {
        let (_chain, receipt) = self.checked_folder(stop, global)?;
        if !receipt.has_statement() {
            return Err(INVALID.into());
        }
        let path = receipt.current().join(STATEMENT);
        let (_, _, bytes) = snapshot(&path, stop, AUDIT_LIMIT as u64)?;
        if bytes != expected {
            return Err(CHANGED.into());
        }
        global.check()?;
        Ok(bytes)
    }

    pub(crate) fn save_statement(
        &mut self,
        bytes: &[u8],
        stop: &Halt,
        global: &Halt,
    ) -> Result<(), String> {
        if bytes.len() > AUDIT_LIMIT || !bytes.starts_with(b"PK\x03\x04") {
            return Err(INVALID.into());
        }
        let (chain, receipt) = self.checked_folder(stop, global)?;
        if receipt.has_statement() {
            return Err(EXISTS.into());
        }
        let path = self.path();
        let destination = path.with_file_name(STATEMENT);
        let (mut original, stamp, _) = snapshot(&self.original.path, stop, INPUT_LIMIT)?;
        let (mut book, book_stamp, _) = snapshot(&path, stop, OUTPUT_LIMIT as u64)?;
        if stamp != self.original.stamp
            || book_stamp != self.book
            || stamp.file_id == book_stamp.file_id
        {
            return Err(CHANGED.into());
        }
        let expected: [u8; 32] = Sha256::digest(bytes).into();
        stop.check()?;
        global.check()?;
        let written = write_exclusive(&destination, |file| {
            stop.check()?;
            global.check()?;
            file.write_all(bytes).map_err(|_| FAILED)?;
            file.sync_all().map_err(|_| FAILED)?;
            let actual = stream(file, None, stop)?;
            if actual.bytes != bytes.len() as u64
                || actual.digest != expected
                || [stamp.file_id, book_stamp.file_id].contains(&actual.file_id)
                || stream(&mut original, None, stop)? != stamp
                || stream(&mut book, None, stop)? != book_stamp
                || identity(&source(&self.original.path)?)? != stamp.file_id
                || identity(&source(&path)?)? != book_stamp.file_id
            {
                return Err(CHANGED.into());
            }
            global.check()?;
            stop.check()?;
            Ok(actual)
        })?;
        // После закрытия дескриптора Windows пересчитывает дату изменения.
        // В квитанцию попадает штамп уже закрытой и повторно открытой копии.
        let next = receipt
            .with_statement(&chain, &destination, &written, stop)
            .map_err(|_| "Файл отчёта записан, но повторная проверка не удалась. Проверь папку.")?;
        next.verify_destination(&chain, stop, global)?;
        self.undo = Some(next);
        Ok(())
    }
}
